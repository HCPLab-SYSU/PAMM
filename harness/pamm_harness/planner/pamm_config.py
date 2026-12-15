"""PAMM planner tools and task instructions."""
from __future__ import annotations

import math

TOOLS = ["observe_forward", "observe_wrist", "observe_map", "observe_node",
         "annotate_node", "annotate_relation", "act_by_instruction", "terminate_episode"]

PREFERENCES = {
    "F": "When tidying, first group items that are used together, then put them away.",
    "C": "When tidying, first group items of the same category, then put them away.",
    "G": "When tidying, prioritize reducing back-and-forth travel and repeated picking and placing. Start with an accessible object.",
    "S": "When tidying, prioritize the proper handling of hazardous and fragile items and maintain safe relationships between items.",
}


def normalize_weights(value):
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) - set("FCGS"):
        raise ValueError("weights must map F/C/G/S to finite nonnegative numbers")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0
           for v in value.values()):
        raise ValueError("Invalid preference weight")
    total = sum(value.values())
    if total <= 0:
        raise ValueError("Preference weights must have a positive sum")
    return {k: value.get(k, 0) / total for k in "FCGS"}


def configure(settings, cfg):
    planner, harness, task = (settings.section(x) for x in ("planner", "harness", "task"))
    cfg.condition = "pamm"
    cfg.tools = list(planner.get("tools", TOOLS))
    if sorted(cfg.tools) != sorted(TOOLS):
        raise ValueError("PAMM uses the registered eight-tool surface")
    cfg.planner_runtime = planner.get("runtime", "codex")
    if cfg.planner_runtime != "codex":
        raise ValueError("Expected planner.runtime = codex")
    cfg.model = planner.get("model", "gpt-6-astra")
    cfg.effort = planner.get("effort", "high")
    cfg.max_turns = int(planner.get("max_turns", 1000))
    cfg.episode_timeout = int(planner.get("episode_timeout_s", 21600))
    cfg.review_every = int(harness.get("review_every", 16))
    cfg.task_instruction = str(task.get("instruction") or "")
    cfg.preference_instruction = str(task.get("preference") or "")
    if cfg.preference_instruction.strip().casefold() in {"e", "effort"}:
        raise ValueError("Choose Functional, Categorical, Greedy or Safety")
    cfg.preference_weights = normalize_weights(task.get("weights"))
    cfg.pamm = settings.section("evaluation")
    from .tools.pamm_action_review import validate_config
    cfg.action_review = validate_config(settings.section("action_review"))
    if cfg.review_every < 1 or cfg.max_turns < 1 or cfg.episode_timeout < 1:
        raise ValueError("Execution budgets must be positive")
    cfg.pamm.setdefault("chunk", 10)
    if not 1 <= int(cfg.pamm["chunk"]) <= 10:
        raise ValueError("PAMM chunk must be between 1 and 10")
    return cfg


def briefing(task, preference, weights=None, control_budget=None):
    import json
    return f'''You supervise a mobile manipulator through eight tools. An action policy performs all physical movement.
Task: {task}
User preference: {preference}
Optional experiment weights: {json.dumps(weights, ensure_ascii=False)}
Control budget: {control_budget if control_budget is not None else 'reported by observation tools'} environment steps at 20 Hz.

Start by calling observe_forward and observe_wrist. Build useful memory from what you see.
observe_map shows the travelled route and your object/relation annotations. Map anchors denote observation locations.
annotate_node(kind, name, caption, observation_id, node_id, camera, bbox) creates or updates your own place/object/container
memory. Use the returned stable ID when seeing the same entity again. bbox is optional normalized [x0,y0,x1,y1].
visibility is observed, occluded, or uncertain. location_description states your interpretation of the object's location.
The stable robot node can be a target of held_by relations. Deactivate superseded relations with active=false.
annotate_relation(source, target, relation, description, evidence_kind, observation_id, active) records your interpretation.
evidence_kind distinguishes visual evidence, instruction text, and semantic inference. observe_node recalls its image.
Use memory for decisions that depend on earlier observations: object order, temporary grouping, holding, and placement.

act_by_instruction(instruction, max_chunks, rationale) asks the action policy to execute a bounded segment.
Write a concise self-contained English instruction using visible object descriptions and the current operation.
Use one object, one operation goal, and one destination per instruction; put your reasoning in rationale.
Omit instruction on subsequent calls to continue active_instruction. Keep the current object and destination through
reviews; provide a revised instruction when new observations justify a goal or recovery-strategy change.
The policy also receives the global task. Ground directions in the current images. The execution returns sampled front
and wrist frames from the whole segment, an action summary, and updated proprioception. Review all returned evidence,
update the relevant nodes/relations, then continue or revise the instruction. A gripper change is a review trigger;
judge actual grasp or release from the images. Physical actions are supplied exclusively by the action policy.
Compare base_path_m and base_turn_rad with net displacement to diagnose circular travel; eef_path_m describes actual
end-effector travel. Combine these summaries with images and visited places when judging progress.
Once holding an object, prioritize stable placement. Change its destination using observed reachability or support
evidence, and record that evidence in rationale. Verify support, release, and stability after hand withdrawal.

Select the next object, approach, grasp, transport, stage, or place according to the user's preference.
F concerns functional grouping, C category grouping, G travel and repeated handling, S hazard handling and safe relations.
Interpret relative importance from the wording; explicit weights control relative strength when supplied.
Resolve object identities and suitable storage locations from the task, images, memory, and semantic knowledge.
Keep uncertain interpretations marked in your descriptions, and revise them as observations arrive.
Prefer one purposeful annotation over repeated narration. Record the reason for each execution or revised instruction.
After a stalled segment, use the returned images and state to give a changed, local instruction.
Use the reported remaining_control_steps to plan the full episode. A review is a checkpoint within an ongoing action;
navigation, approach, grasp, and placement can each span many reviews. Continue a useful operation across segments.
For an incomplete task, use the remaining budget to revise the local goal, revisit observations, or recover and retry.
Repeated motion calls for diagnosis and continued planning. Use up to 16 model calls per segment while an operation
is making progress. Commit terminate_episode(reason) when the task is visibly complete, explaining the observed result.
G and S preferences guide object order, routes, and handling. Base termination on visible completion, execution-fault
evidence, or safety evidence, and record that evidence in reason. Ordinary detours and a missed grasp call for recovery
using the remaining budget. Preserve the current goal across a review when the operation is still progressing.
When a tool reports episode_over=true, end with a concise account of observed progress.
'''
