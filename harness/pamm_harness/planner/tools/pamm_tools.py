"""PAMM tools for the stdio MCP server."""
from __future__ import annotations

import json
import atexit
import math
import os
from pathlib import Path
import time
import uuid

import numpy as np
from PIL import Image as PILImage, ImageDraw
from mcp.server.fastmcp import FastMCP, Image

from .ablation import ReviewScheduler
from .pamm_client import EnvironmentClient, PolicyClient
from .pamm_memory import ReferenceMemory
from .pamm_action_review import ActionReviewer, memory_context


class Harness:
    def __init__(self, env, policy, directory, task, review_every=16, chunk=10,
                 review_config=None, preference='', weights=None):
        self.env, self.policy = env, policy
        if not 1 <= chunk <= 10:
            raise ValueError('PAMM chunk must be between 1 and 10')
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.task, self.chunk = task, chunk
        self.scheduler = ReviewScheduler(review_every)
        self.memory = ReferenceMemory()
        self.latest = None
        self.active_instruction = None
        self.last_mode = None
        self.inference_seconds = 0.
        self.call_count = 0
        health = env.health()
        self.control_budget = int(health["max_steps"])
        self.preference, self.weights = preference, weights
        self.previous_motion = None
        self.reviewer = (ActionReviewer(review_config, health['action_metadata'])
                         if review_config and review_config.get('enabled') else None)
        if self.reviewer:
            atexit.register(self.reviewer.close)

    def log(self, kind, **data):
        with (self.directory / "harness.jsonl").open("a") as f:
            f.write(json.dumps({"time": time.time(), "kind": kind, **data}, ensure_ascii=False) + "\n")

    def save_memory(self):
        path = self.directory / "reference_state.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(self.memory.snapshot(full=True), ensure_ascii=False, indent=2))
        temp.replace(path)

    def capture(self, observation):
        self.latest = observation
        step = int(observation["step"])
        observation_id = str(observation["observation_id"].item())
        frames = {}
        for camera, key in (("front", "image"), ("wrist", "wrist_image")):
            path = self.directory / f"obs_{step:06d}_{camera}.png"
            PILImage.fromarray(observation[key]).save(path)
            frames[camera] = str(path)
        self.memory.observe(observation_id, observation["state"], frames,
                            states=observation.get("trajectory_states"))
        return {"observation_id": observation_id, "step": step, "frames": frames,
                "state": observation["state"].tolist(), "control_budget": self.control_budget,
                "remaining_control_steps": max(0, self.control_budget-step)}

    def observe(self, camera):
        with self.scheduler.lock:
            frame = self.capture(self.env.observe())
            self.save_memory()
            return [json.dumps({k: v for k, v in frame.items() if k != "frames"}),
                    Image(path=frame["frames"][camera])]

    def map(self):
        with self.scheduler.lock:
            if self.latest is None:
                self.capture(self.env.observe())
            state = self.memory.snapshot()
            canvas = PILImage.new("RGB", (640, 480), "#101820")
            draw = ImageDraw.Draw(canvas)
            path = self.memory.path
            if path:
                xs, ys = zip(*path)
                x0, y0, x1, y1 = min(xs)-.5, min(ys)-.5, max(xs)+.5, max(ys)+.5
                scale = min(560/(x1-x0), 360/(y1-y0))
                point = lambda xy: (40+(xy[0]-x0)*scale, 420-(xy[1]-y0)*scale)
                if len(path) > 1:
                    draw.line([point(p) for p in path], fill="#53b9df", width=3)
                for n in self.memory.places:
                    x, y = point(n["xy"])
                    draw.ellipse((x-6,y-6,x+6,y+6), fill="#f5c969")
                    draw.text((x+8,y-8), n["id"], fill="white")
                x,y=point(self.latest["state"][8:10]);draw.ellipse((x-5,y-5,x+5,y+5),fill="#ff625f")
            draw.text((20,15), "Travelled base route and observation places (world x/y)", fill="white")
            target = self.directory / "observed_map.png"
            canvas.save(target)
            self.save_memory()
            return [json.dumps(state, ensure_ascii=False), Image(path=str(target))]

    def execute(self, instruction=None, max_chunks=16, rationale=""):
        with self.scheduler.lock:
            instruction = instruction.strip() if instruction is not None else ""
            instruction = instruction or self.active_instruction
            if not instruction or len(instruction) > 700:
                raise ValueError("Provide a concise instruction of 1 to 700 characters")
            if not 1 <= max_chunks <= self.scheduler.interval:
                raise ValueError(f"max_chunks must be in 1..{self.scheduler.interval}")
            before = self.env.observe()
            if bool(before["done"]):
                return [json.dumps({"episode_over": True, "steps_taken_total": int(before["step"]),
                                    "control_budget": self.control_budget,
                                    "remaining_control_steps": max(0, self.control_budget-int(before["step"]))})]
            grant = self.scheduler.begin(instruction)
            self.active_instruction = instruction
            segment_id = uuid.uuid4().hex
            prompt = f"{self.task.strip()} Current action: {instruction.strip()}"
            trace = [self.capture(before)]
            modes, grip_changes, reason = [], 0, "segment_budget"
            initial_state = before["state"].copy()
            base_path_m = base_turn_rad = eef_path_m = 0.
            self.log("segment_start", segment_id=segment_id, generation=grant, instruction=instruction,
                     actual_policy_prompt=prompt, rationale=rationale, max_chunks=max_chunks)
            try:
                for index in range(max_chunks):
                    obs = self.latest
                    if grant != self.scheduler.generation:
                        raise RuntimeError("Stale execution grant")
                    actions, seconds = self.policy.act(obs, prompt)
                    self.call_count += 1
                    self.inference_seconds += seconds
                    raw = actions[:min(self.chunk, self.control_budget-int(obs['step']))]
                    command_id = f"{segment_id}:{index}"
                    submitted = raw
                    if self.reviewer:
                        context = dict(task=self.task, preference=self.preference, weights=self.weights,
                            active_instruction=self.active_instruction, previous_motion=self.previous_motion,
                            memory=memory_context(self.memory.snapshot()), step=int(obs['step']),
                            observation_id=trace[-1]['observation_id'], frames=trace[-1]['frames'])
                        submitted, review = self.reviewer.review(obs, raw, context)
                        self.log('action_review', command_id=command_id, segment_id=segment_id,
                                 generation=grant, **review)
                        if review['fallback'] and self.reviewer.config.get('require_review'):
                            raise RuntimeError('Review service unavailable; the chunk was withheld')
                    if grant != self.scheduler.generation:
                        raise RuntimeError("Stale execution grant")
                    mode = 1 if submitted[-1, 11] >= 0 else -1
                    result = self.env.step(submitted, int(obs["version"]), command_id)
                    states = np.vstack([obs["state"], result.get("trajectory_states", [result["state"]])])
                    chunk_path = float(np.linalg.norm(np.diff(states[:,8:10], axis=0), axis=1).sum())
                    base_path_m += chunk_path
                    eef_path_m += float(np.linalg.norm(np.diff(states[:,13:16], axis=0), axis=1).sum())
                    a, b = states[:-1], states[1:]
                    chunk_turn = float(np.abs(np.arctan2(
                        b[:,11]*a[:,10]-b[:,10]*a[:,11], b[:,10]*a[:,10]+b[:,11]*a[:,11])).sum())
                    base_turn_rad += chunk_turn
                    after = result["state"]
                    gripper_changed = abs(float(after[7] - obs["state"][7])) > .008
                    grip_changes += int(gripper_changed)
                    chunk_modes = np.where(submitted[:,11] >= 0, 1, -1)
                    mode_changed = bool(np.any(chunk_modes != mode)) or (self.last_mode is not None and self.last_mode != mode)
                    self.last_mode = mode
                    modes.append(mode)
                    displacement = float(np.linalg.norm(after[8:10] - obs["state"][8:10]))
                    self.previous_motion = dict(start_step=int(obs['step']), end_step=int(result['step']),
                        base_path_m=chunk_path, base_displacement_m=displacement, base_turn_rad=chunk_turn,
                        gripper_delta=float(after[7]-obs['state'][7]), gripper_changed=gripper_changed)
                    previous = obs['state']
                    yaw_delta = abs(math.atan2(after[11]*previous[10]-after[10]*previous[11],
                                               after[10]*previous[10]+after[11]*previous[11]))
                    blocked = (displacement < .003 and yaw_delta < .01
                               and float(np.linalg.norm(after[:7]-previous[:7])) < .003
                               and abs(float(after[12]-previous[12])) < .002
                               and float(np.linalg.norm(after[13:16]-previous[13:16])) < .003
                               and abs(float(after[7]-previous[7])) < .002)
                    stalled = blocked and self.scheduler.blocked_streak >= 1
                    trigger = "gripper_change" if gripper_changed else "mode_change" if mode_changed else "stalled" if stalled else None
                    natural = bool(result["done"]) or bool(trigger) or (index+1 == max_chunks and max_chunks < self.scheduler.interval)
                    handoff = self.scheduler.commit(grant, blocked=blocked, natural=natural)
                    frame = self.capture(result)
                    trace.append(frame)
                    self.log("policy_commit", segment_id=segment_id, command_id=command_id,
                             step=int(result["step"]), instruction=prompt, raw_actions=submitted.tolist(),
                             model_actions=raw.tolist(),
                             inference_seconds=seconds, observation_id=frame["observation_id"], trigger=trigger)
                    if handoff or bool(result["done"]):
                        reason = "environment_end" if bool(result["done"]) else trigger or handoff
                        break
            except Exception as exc:
                self.scheduler.fail()
                self.log("execution_error", segment_id=segment_id, error=str(exc))
                raise
            self.save_memory()
            last = self.latest
            count = min(8, len(trace))
            picks = sorted({round(i*(len(trace)-1)/max(1,count-1)) for i in range(count)})
            status = {"episode_over": bool(last["done"]), "steps_taken_total": int(last["step"]),
                      "control_steps_this_segment": int(last["step"])-int(before["step"]),
                      "control_budget": self.control_budget,
                      "remaining_control_steps": max(0, self.control_budget-int(last["step"])),
                      "handoff": reason, "segment_id": segment_id, "review": self.scheduler.snapshot(),
                      "active_instruction": self.active_instruction,
                      "base_path_m": base_path_m, "base_turn_rad": base_turn_rad, "eef_path_m": eef_path_m,
                      "base_displacement_m": float(np.linalg.norm(last["state"][8:10]-initial_state[8:10])),
                      "eef_displacement_m": float(np.linalg.norm(last["state"][13:16]-initial_state[13:16])),
                      "gripper_transitions": grip_changes, "control_modes": modes,
                      "proprioception": last["state"].tolist(), "reference_state": self.memory.snapshot()}
            self.log("segment_end", **status)
            content = [json.dumps(status, ensure_ascii=False)]
            for i in picks:
                frame = trace[i]
                content.append(json.dumps({"observation_id": frame["observation_id"], "control_step": frame["step"],
                                           "view_order": ["front", "wrist"]}))
                content.extend(Image(path=frame["frames"][camera]) for camera in ("front", "wrist"))
            return content


mcp = FastMCP("pamm")
_harness = None


def harness():
    global _harness
    if _harness is None:
        _harness = Harness(EnvironmentClient(os.environ["PAMM_SERVER_URL"]),
                           PolicyClient(os.environ["PAMM_VLA_URL"]), os.environ["PAMM_LIVE_DIR"],
                           os.environ["PAMM_INSTRUCTION"], int(os.environ.get("PAMM_REVIEW_EVERY", "16")),
                           int(os.environ.get("PAMM_CHUNK", "10")),
                           json.loads(os.environ.get('PAMM_ACTION_REVIEW', '{}')),
                           os.environ.get('PAMM_PREFERENCE', ''),
                           json.loads(os.environ.get('PAMM_PREFERENCE_WEIGHTS', 'null')))
    return _harness


@mcp.tool()
def observe_forward() -> list:
    """Observe the current front RGB image and robot proprioception."""
    return harness().observe("front")


@mcp.tool()
def observe_wrist() -> list:
    """Observe the current wrist RGB image and robot proprioception."""
    return harness().observe("wrist")


@mcp.tool()
def observe_map() -> list:
    """Read travelled observation places, your object nodes and preference relations."""
    return harness().map()


@mcp.tool()
def annotate_node(kind: str, name: str, caption: str, observation_id: str,
                  node_id: str | None = None, camera: str = "front", bbox: list[float] | None = None,
                  visibility: str = "observed", location_description: str = "") -> list:
    """Create/update an observed place, object, or container. Supply node_id to preserve identity."""
    h = harness()
    with h.scheduler.lock:
        row = h.memory.annotate_node(kind, name, caption, observation_id, node_id, camera, bbox,
                                     visibility, location_description)
        h.save_memory(); h.log("annotate_node", node=row)
        return [json.dumps(row, ensure_ascii=False)]


@mcp.tool()
def annotate_relation(source: str, target: str, relation: str, description: str,
                      evidence_kind: str, observation_id: str | None = None, active: bool = True) -> list:
    """Record a relation between known nodes with visual, instruction, or inference evidence."""
    h = harness()
    with h.scheduler.lock:
        row = h.memory.annotate_relation(source, target, relation, description, evidence_kind, observation_id, active)
        h.save_memory(); h.log("annotate_relation", relation=row)
        return [json.dumps(row, ensure_ascii=False)]


@mcp.tool()
def observe_node(node_id: str) -> list:
    """Recall the image and annotation attached to a stable node ID."""
    h = harness()
    with h.scheduler.lock:
        row, path = h.memory.recall(node_id)
        return [json.dumps(row, ensure_ascii=False)] + ([Image(path=str(path))] if path else [])


@mcp.tool()
def act_by_instruction(instruction: str | None = None, max_chunks: int = 16, rationale: str = "") -> list:
    """Execute a bounded policy segment. Omit instruction to continue the previous goal; provide it on the first call."""
    return harness().execute(instruction, max_chunks, rationale)


@mcp.tool()
def terminate_episode(reason: str) -> list:
    """End the episode at the current state and record your completion judgement."""
    h = harness()
    with h.scheduler.lock:
        result = h.env.terminate(reason)
        h.scheduler.correction()
        h.save_memory(); h.log("terminate_episode", reason=reason)
        return [json.dumps(result)]


if __name__ == "__main__":
    mcp.run()
