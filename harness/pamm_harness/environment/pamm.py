"""PAMM observations and environment scoring."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import shutil
import sys
import time
import uuid

import numpy as np

from pamm_harness.planner.tools.pamm_client import pack, unpack


class PAMMEnvironment:
    def __init__(self, row, output, eval_root, helper_root, max_steps=None, video=True, metrics=False, spl=False, ne=False, export=False, spl_cache=None, metric_weights=None):
        sys.path.insert(0, str(Path(eval_root).resolve()))
        sys.path.insert(0, str(Path(helper_root).resolve()))
        from readonly_assets import install
        from pamm.policy_contract import open_env, scene_prompt
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        install(self.output / "tmp_assets")
        self.row, self.episode_id = row, uuid.uuid4().hex
        self.started = time.monotonic()
        self.env, self.observation, self.info = open_env(row["config"], "annotate_v2", max_steps)
        self.reset_seconds = time.monotonic()-self.started
        self.task = scene_prompt(self.env)
        self.metadata = self.env.action_metadata()
        self.done = False
        self.manual_reason = None
        self.commands = set()
        self.last_command, self.last_response = None, None
        self.control_steps = 0
        self.inference_calls = 0
        self.clipped = 0
        self.base_travel_m = self.eef_travel_m = 0.
        self.metric_options = dict(metrics=metrics or spl or ne, spl=spl, ne=ne, export=export, spl_cache=spl_cache, weights=metric_weights)
        self.log = (self.output / "control_trace.jsonl").open("w")
        self.evidence = (self.output / "evaluator_trace.jsonl").open("w")
        self.video = None
        if video:
            import imageio.v2 as imageio
            self.video = imageio.get_writer(str(self.output / "rollout.mp4"), fps=20, macro_block_size=1)
        self.report = None

    def public_observation(self, states=None):
        # Explicit allowlist: evaluator info, object identities, targets and rewards stay here.
        return {"image": self.observation["image"], "wrist_image": self.observation["wrist_image"],
                "state": self.observation["state"], "step": np.array(self.control_steps),
                "version": np.array(self.control_steps), "done": np.array(self.done),
                "episode_id": np.array(self.episode_id),
                "observation_id": np.array(f"{self.episode_id}:{self.control_steps}"),
                "trajectory_states": np.asarray(states if states is not None else [self.observation["state"]], dtype=np.float32)}

    def health(self):
        return {"backend": "pamm", "episode_id": self.episode_id, "task": self.task,
                "max_steps": self.env.max_steps, "control_hz": 20, "action_dim": 12,
                "state_dim": 20, "cameras": 2, "episode_over": self.done,
                "steps_taken_total": self.control_steps, "action_metadata": self.public_action_metadata()}

    def public_action_metadata(self):
        metadata = {k:self.metadata[k] for k in
                    ('dimension','mode_index','frequency_hz','low','high','splits','mode_description')}
        parts = self.env.env.robots[0].part_controllers
        metadata['controllers'] = {}
        for name in ('right','base','torso'):
            controller = parts[name]
            row = {'type':type(controller).__name__}
            for key in ('input_type','input_ref_frame','input_min','input_max','output_min','output_max'):
                value = getattr(controller,key,None)
                if value is not None:
                    row[key] = value if isinstance(value,str) else np.asarray(value).tolist()
            metadata['controllers'][name] = row
        return metadata

    def step(self, packet):
        from pamm.policy_contract import native_action
        from pamm.interactive_env import jsonable
        command = str(packet["command_id"].item())
        if str(packet["episode_id"].item()) != self.episode_id:
            raise ValueError("Execution belongs to a previous episode")
        if command == self.last_command:
            return self.last_response
        if command in self.commands:
            raise ValueError("Command was already committed; inspect current observation")
        if self.done or int(packet["version"]) != self.control_steps:
            raise ValueError("Episode ended or observation version is stale")
        raw = packet["actions"]
        if raw.ndim != 2 or raw.shape[1] != 12 or not 1 <= len(raw) <= 10:
            raise ValueError("Expected 1..10 native 12D actions")
        converted = [native_action(a, self.metadata) for a in raw]
        self.commands.add(command)
        self.inference_calls += 1
        states = []
        for index, (action, clipped) in enumerate(converted):
            previous = self.observation['state'].copy()
            self.observation, _, terminated, truncated, self.info = self.env.step(action)
            current = self.observation['state']
            self.base_travel_m += float(np.linalg.norm(current[8:10]-previous[8:10]))
            self.eef_travel_m += float(np.linalg.norm(current[13:16]-previous[13:16]))
            self.control_steps += 1
            self.clipped += clipped
            self.done = bool(terminated or truncated)
            states.append(self.observation["state"].copy())
            self.log.write(json.dumps({"step": self.control_steps, "command_id": command,
                                      "raw_action": raw[index].tolist(), "executed_action": action.tolist(),
                                      "state": self.observation["state"].tolist()})+"\n")
            self.evidence.write(json.dumps(jsonable({"step": self.control_steps, "takes": self.env.observer.takes,
                         "objects": self.info["objects"], "physical_events": self.info["physical_events"]}))+"\n")
            if self.video:
                self.video.append_data(np.concatenate([self.observation["image"], self.observation["wrist_image"]], axis=1))
            if self.done:
                break
        self.log.flush(); self.evidence.flush()
        self.last_command = command
        self.last_response = self.public_observation(states)
        progress = self.output / "live.json"
        temp = progress.with_suffix(".tmp")
        temp.write_text(json.dumps({"step": self.control_steps, "decisions": self.inference_calls,
                                   "done": self.done, "max_steps": self.env.max_steps}))
        temp.replace(progress)
        return self.last_response

    def terminate(self, reason):
        if not self.done:
            self.manual_reason = reason
            self.done = True
        return {"episode_over": True, "steps_taken_total": self.control_steps}

    def finalize(self):
        if self.report is not None:
            return self.report
        from pamm.policy_contract import severe_events
        from pamm.interactive_env import jsonable
        if not self.done:
            self.terminate("driver_finalization")
        self.log.close(); self.evidence.close()
        if self.video:
            self.video.close(); self.video = None
        info = self.info
        objects = info["objects"]
        report = dict(schema="pamm-eval/1", request=self.row["id"], split=self.row["split"],
                      target=self.row["config"]["target"], n_objects=self.row["config"]["n_tidy"],
                      prompt=self.task, max_steps=self.env.max_steps, contact_response="annotate_v2",
                      success=bool(info["success"]), end_reason=self.manual_reason or info["end_reason"],
                      steps=self.control_steps, decisions=self.inference_calls,
                      homes=sum(s["home"] is True for s in objects.values()), objects=len(objects),
                      takes=self.env.observer.takes,
                      severe_events=len(severe_events(info)), quality=info["quality"],
                      clipped_components=self.clipped, reset_seconds=self.reset_seconds,
                      base_travel_m=self.base_travel_m, eef_travel_m=self.eef_travel_m,
                      rollout_seconds=time.monotonic()-self.started-self.reset_seconds)
        report["clean_success"] = report["success"] and not report["severe_events"]
        from collections import Counter
        pick_counts = Counter(e['obj'] for e in self.env.observer.events if e['kind']=='take')
        report['picks_by_object'] = dict(pick_counts)
        report['repeated_picks'] = sum(max(0,count-1) for count in pick_counts.values())
        report['severe_events_total'] = sum(bool(e.get('severe')) for e in self.env.quality_events)
        if self.control_steps and (self.metric_options["metrics"] or self.metric_options["export"]):
            options = self.metric_options
            trajectory = self.output / ("trajectory" if options["export"] else "trajectory.tmp")
            exported = self.env.export(trajectory)
            if options["metrics"]:
                from pamm.evaluation_metrics import evaluate_export
                report["metrics"] = evaluate_export(trajectory, self.output, env=self.env,
                    weights=options["weights"], spl=options["spl"], ne=options["ne"], spl_cache=options["spl_cache"])
            if options["export"]:
                report["export"] = exported
            else:
                shutil.rmtree(trajectory)
        if not self.metric_options["export"]:
            shutil.rmtree(self.output / "replay_models", ignore_errors=True)
        self.env.close()
        self.report = jsonable(report)
        (self.output / "environment_report.json").write_text(json.dumps(self.report, indent=2, ensure_ascii=False))
        return self.report


def serve(args):
    row = json.loads(Path(args.row).read_text())
    environment = PAMMEnvironment(row, args.out, args.eval_root, args.helper_root, args.steps,
                                   video=not args.no_video,
                                   metrics=args.metrics, spl=args.spl, ne=args.ne, export=args.export,
                                   spl_cache=args.spl_cache, metric_weights=args.metric_weights)

    class Handler(BaseHTTPRequestHandler):
        def send(self, data, kind="application/json"):
            self.send_response(200); self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                self.send(json.dumps(environment.health()).encode())
            elif self.path == "/observe":
                self.send(pack(**environment.public_observation()), "application/octet-stream")
            else:
                self.send_error(404)

        def do_POST(self):
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 8_000_000:
                    raise ValueError("Invalid packet size")
                data = self.rfile.read(size)
                if self.path == "/step":
                    self.send(pack(**environment.step(unpack(data))), "application/octet-stream")
                elif self.path == "/terminate":
                    self.send(json.dumps(environment.terminate(json.loads(data)["reason"])).encode())
                elif self.path == "/finalize":
                    self.send(json.dumps(environment.finalize()).encode())
                else:
                    self.send_error(404)
            except Exception as exc:
                import traceback
                traceback.print_exc()
                self.send_error(500, str(exc))

        def log_message(self, *args):
            pass

    print(json.dumps({"ready": True, **environment.health()}), flush=True)
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--row", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--eval-root", required=True)
    parser.add_argument("--helper-root", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--no-video", action="store_true")
    for option in ("metrics", "spl", "ne", "export"):
        parser.add_argument("--"+option, action="store_true")
    parser.add_argument("--spl-cache")
    parser.add_argument("--metric-weights", type=lambda s: dict(zip("FCGS", map(float, s.split(",")))))
    serve(parser.parse_args())


if __name__ == "__main__":
    main()
