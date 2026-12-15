"""Audit recorded paired rollouts without opening or changing the live environment."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from pamm_harness.planner.pamm_plan import read_plan, expected_episodes
import subprocess
import numpy as np

from pamm_harness.planner.pamm_config import PREFERENCES, TOOLS, briefing
from pamm_harness.planner.tools.pamm_action_review import adjusted_actions, review_metrics


def read(path):
    return json.loads(path.read_text())


def records(path):
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def finite_vector(value, size):
    return (isinstance(value, list) and len(value) == size
            and all(isinstance(v, (int, float)) and math.isfinite(v) for v in value))


def audit_action_reviews(events, config, check):
    """Check successful-attempt review/commit pairs; check accepts (condition, name)."""
    reviews = [e for e in events if e['kind']=='action_review']
    commits = [e for e in events if e['kind']=='policy_commit']
    enabled = config.get('enabled',False)
    check(len(reviews)==(len(commits) if enabled else 0), 'review_call_count')
    if not enabled:
        return
    check([e['command_id'] for e in reviews]==[e['command_id'] for e in commits], 'review_command_order')
    check(len({e['command_id'] for e in reviews})==len(reviews), 'unique_review_commands')
    starts = {e['segment_id']:e for e in events if e['kind']=='segment_start'}
    for review, commit in zip(reviews,commits):
        try:
            raw = np.asarray(review['original_actions'],dtype=np.float32)
            ctx = review['context']
            check(raw.ndim==2 and raw.shape[1]==12 and 1<=len(raw)<=10 and np.isfinite(raw).all(), 'review_action_dimensions')
            expected = raw if review['decision']=='pass' else adjusted_actions(
                raw,review['proposed_actions'],ctx['action_spec'],config.get('max_delta',.05),config.get('max_rotation_delta'))
            check(ctx['max_delta']==config.get('max_delta',.05) and
                  ctx.get('max_rotation_delta')==config.get('max_rotation_delta'), 'review_limits_match_config')
            check(review['decision'] in ('pass','adjust') and
                  (not review['fallback'] or review['decision']=='pass'), 'review_decision')
            check(review['original_actions']==commit['model_actions'] and
                  review['submitted_actions']==commit['raw_actions'] and
                  np.array_equal(expected,np.asarray(commit['raw_actions'],dtype=np.float32)), 'review_action_alignment')
            start = starts[commit['segment_id']]
            check(review['generation']==start['generation'] and ctx['active_instruction']==start['instruction'], 'review_generation_and_goal')
            check(ctx['step']<commit['step'] and int(ctx['observation_id'].rsplit(':',1)[-1])==ctx['step'], 'review_observation_step')
            check(set(ctx['frames'])=={'front','wrist'} and all(Path(p).is_file() for p in ctx['frames'].values()), 'review_image_evidence')
            check(len(ctx['memory']['relations'])<=8 and all(r['active'] and r['relation'] in {'held_by','on','in'}
                  for r in ctx['memory']['relations']), 'review_relation_context')
            check(math.isfinite(review['elapsed_seconds']) and review['elapsed_seconds']>=0, 'review_elapsed_seconds')
        except (KeyError,ValueError,TypeError,IndexError):
            check(False,'review_record_schema')


def audit(root):
    manifest = read(root / "manifest.json")
    lineage = read(root / "source_lineage.json") if (root / "source_lineage.json").exists() else {}
    rows, failures, paired = [], [], defaultdict(dict)

    def check(condition, context, name):
        if not condition:
            failures.append({"episode": context, "check": name})

    transport_fingerprints = set()
    for change in lineage.get("transport_changes", []):
        prior = read(root / change["prior_manifest"])
        prior_fingerprint = prior.pop("fingerprint")
        prior_digest = hashlib.sha256(json.dumps(prior, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        current = {key:value for key,value in manifest.items() if key != "fingerprint"}
        prior["config"]["pamm"]["planner_proxy_url"] = current["config"]["pamm"]["planner_proxy_url"]
        equivalent = prior_digest == prior_fingerprint and prior == current
        check(equivalent, "manifest", "transport_change_preserves_source_and_experiment")
        if equivalent:
            transport_fingerprints.add(prior_fingerprint)

    for path in sorted(root.glob("*_*/report.json")):
        report = read(path)
        if report.get("status") != "completed":
            continue
        label = path.parent.name
        attempt = path.parent / f"attempt_{report['attempt']:02d}"
        inp = read(attempt / "input.json")
        request = read(attempt / "evaluator/request.json")
        request_config = request["config"]
        condition, index = report["condition"], report["index"]
        check({k:v for k,v in report.items() if k not in {"index", "attempt", "fingerprint", "policy_seed"}}
              == read(attempt / "report.json"), label, "selected_attempt_matches_report")
        check(report["request"] == manifest["requests"][index] == request["id"], label, "request_identity")
        expected_state = request_config["expected_initial_state_id"]
        expected_seed = int.from_bytes(hashlib.sha256(f"42:{expected_state}".encode()).digest()[:4], "big")
        check(inp["physical_initial_state_id"] == expected_state, label, "physical_initial_state_id")
        check(report["policy_seed"] == inp["policy_seed"] == expected_seed, label, "policy_seed")
        check(report["max_steps"] == inp["control_budget"] == (manifest.get("steps_override") or {4:14000, 5:17000, 6:20000}[report["objects"]]),
              label, "control_budget")
        check(report["contact_response"] == "annotate_v2", label, "contact_response")
        check(set(inp) == {"condition", "task", "preference", "weights", "policy_seed",
                           "physical_initial_state_id", "control_budget"}, label, "user_input_fields")
        check(inp["preference"] == (PREFERENCES[report["target"]] if condition == "harness" else ""),
              label, "fixed_preference_text_or_direct_policy_baseline")
        check(inp["weights"] is None, label, "formal_optional_weights")
        retained_baseline = condition == "baseline" and any(
            (entry == index and report["fingerprint"] == lineage.get("prior_fingerprint"))
            if isinstance(entry, int) else
            (entry["index"] == index and entry["fingerprint"] == report["fingerprint"])
            for entry in lineage.get("retained_baselines", []))
        check(report["fingerprint"] == manifest["fingerprint"] or retained_baseline
              or report["fingerprint"] in transport_fingerprints,
              label, "source_manifest_or_documented_lineage")

        metric_config = manifest['config']['pamm']
        if metric_config.get('metrics') or metric_config.get('spl') or metric_config.get('ne'):
            metric_path = attempt/'evaluator/metrics.json'
            check(metric_path.exists() and read(metric_path)==report.get('metrics'),label,'metrics_report_matches')
            metric = report.get('metrics',{})
            for name in ('spl','ne'):
                if metric_config.get(name):
                    check(metric.get('enabled',{}).get(name) and name.upper() in metric,label,name+'_recorded')
            check((attempt/'evaluator/metrics_trace.jsonl').is_file() and
                  (attempt/'evaluator/metrics_evidence.json').is_file(),label,'metric_evidence_saved')
            if metric_config.get('export'):
                check((attempt/'evaluator/trajectory/trajectory.npz').is_file(),label,'complete_export_saved')

        control_path = attempt / "evaluator/control_trace.jsonl"
        controls = list(records(control_path))
        chunks = defaultdict(list)
        valid_dimensions, continuous_steps = True, True
        for number, control in enumerate(controls, 1):
            continuous_steps &= control["step"] == number
            valid_dimensions &= (finite_vector(control["raw_action"], 12)
                                 and finite_vector(control["executed_action"], 12)
                                 and finite_vector(control["state"], 20))
            chunks[control["command_id"]].append(control)
        check(continuous_steps and len(controls) == report["steps"], label, "all_control_steps_recorded")
        check(valid_dimensions, label, "finite_action12_state20")
        check(all(1 <= len(chunk) <= 10 for chunk in chunks.values()), label, "at_most_ten_controls_per_chunk")
        check(len(chunks) == report["decisions"] == report["policy_calls"], label, "policy_control_call_count")
        video = attempt / "evaluator/rollout.mp4"
        check(video.exists() and video.stat().st_size > 1024, label, "video_present")
        video_probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                      "-show_entries", "stream=width,height,nb_frames", "-of", "json", str(video)],
                                     capture_output=True, text=True, timeout=30)
        streams = json.loads(video_probe.stdout).get("streams", []) if video_probe.returncode == 0 else []
        check(len(streams) == 1 and streams[0].get("width") == 448 and streams[0].get("height") == 224
              and int(streams[0].get("nb_frames", -1)) == report["steps"], label, "dual_camera_video_dimensions_and_frames")
        check((attempt / "evaluator/evaluator_trace.jsonl").is_file(), label, "private_scoring_trace_present")
        first_take, first_home = None, None
        take_events = set()
        for physical in records(attempt / "evaluator/evaluator_trace.jsonl"):
            for event in physical["physical_events"]:
                if event.get("kind") == "take":
                    take_events.add((event["obj"], event["step"], event.get("take_index")))
                    if first_take is None:
                        first_take = event["step"]
            if first_home is None and any(obj.get("home") for obj in physical["objects"].values()):
                first_home = physical["step"]
        check(len(take_events) == report["takes"], label, "physical_take_events_match_score")

        policy_rows = list(records(attempt / "policy_audit.jsonl"))
        resets = [row for row in policy_rows if "reset_seed" in row]
        calls = [row for row in policy_rows if "prompt" in row]
        check(len(resets) == 1 and resets[0]["reset_seed"] == expected_seed, label, "model_reset")
        check(len(calls) == report["policy_calls"], label, "actual_encoded_prompt_count")
        check(all(row["call"] == i and row["seed"] == expected_seed for i, row in enumerate(calls, 1)),
              label, "policy_call_sequence_and_seed")
        full_windows = sum(row["token_count"] >= row["token_shape"][-1] for row in calls)

        row = {"episode": label, "attempt": report["attempt"], "condition": condition,
               "request": report["request"], "target": report["target"], "steps": len(controls),
               "policy_calls": len(calls), "initial_state_id": expected_state, "policy_seed": expected_seed,
               "control_trace_sha256": hashlib.sha256(control_path.read_bytes()).hexdigest(),
               "success": report["success"], "homes": report["homes"], "objects": report["objects"],
               "video_bytes": video.stat().st_size if video.exists() else 0,
               "filled_token_windows": full_windows, "first_take_step": first_take, "first_home_step": first_home}
        if condition == "harness":
            planner_input = read(attempt / "planner/input.json")
            check(set(planner_input) == {"task", "preference", "weights", "briefing", "model", "effort", "control_budget"},
                  label, "planner_text_input_fields")
            check(planner_input["briefing"] == briefing(inp["task"], inp["preference"], inp["weights"], inp["control_budget"]),
                  label, "planner_briefing_from_natural_language_only")
            check(planner_input["control_budget"] == inp["control_budget"], label, "planner_receives_control_budget")
            check(planner_input["model"] == "gpt-6-astra" and planner_input["effort"] == "high",
                  label, "planner_configuration")
            trajectory = list(records(attempt / "planner/trajectory.jsonl"))
            inventories = [event["tools"] for event in trajectory if event["kind"] == "mcp_status"]
            check(len(inventories) == 1 and set(inventories[0]) == set(TOOLS), label, "exact_eight_tool_inventory")
            actual_tools = Counter(event["name"].removeprefix("mcp__env__")
                                   for event in trajectory if event["kind"] == "tool_use")
            check(set(actual_tools) <= set(TOOLS) and dict(actual_tools) == report["tool_calls"],
                  label, "only_declared_planner_tools_used")
            events = list(records(attempt / "planner/harness.jsonl"))
            review_config = manifest['config'].get('action_review',{})
            audit_action_reviews(events,review_config,lambda ok,name:check(ok,label,name))
            if 'action_review_enabled' in report:
                check(all(report.get(k)==v for k,v in review_metrics(events,review_config.get('enabled',False)).items()),
                      label,'review_summary_matches_events')
            starts = {e["segment_id"]: e for e in events if e["kind"] == "segment_start"}
            commits = [e for e in events if e["kind"] == "policy_commit"]
            ends = [e for e in events if e["kind"] == "segment_end"]
            check(len(commits) == len(calls), label, "inferred_chunks_committed")
            check([e["instruction"] for e in commits] == [e["prompt"] for e in calls],
                  label, "committed_prompt_equals_model_encoded_prompt")
            aligned = True
            for commit in commits:
                actual = chunks.get(commit["command_id"], [])
                start = starts[commit["segment_id"]]
                aligned &= (commit["instruction"] == start["actual_policy_prompt"]
                            and [c["raw_action"] for c in actual] == commit["raw_actions"][:len(actual)]
                            and len(actual) > 0)
            check(aligned, label, "planner_segment_to_physical_action_alignment")
            for review in (e for e in events if e['kind']=='action_review'):
                spec=review['context']['action_spec']
                for actual in chunks.get(review['command_id'],[]):
                    native=np.asarray(actual['raw_action'],dtype=np.float32)
                    native[[6,11]]=np.where(native[[6,11]]>=0,1.,-1.)
                    native=np.clip(native,spec['low'],spec['high']).astype(np.float32)
                    check(np.array_equal(native,np.asarray(actual['executed_action'],dtype=np.float32)),
                          label,'review_submitted_to_native_action_conversion')
            segment_counts = Counter(e["segment_id"] for e in commits)
            check(all(count <= starts[segment]["max_chunks"] <= 16 for segment, count in segment_counts.items()),
                  label, "review_within_sixteen_model_calls")
            check(len(ends) == len(starts), label, "all_segments_returned_to_planner")
            check(all(end["control_budget"] == inp["control_budget"] and
                      end["remaining_control_steps"] == max(0, inp["control_budget"]-end["steps_taken_total"])
                      for end in ends), label, "remaining_budget_in_review_feedback")
            state = read(attempt / "planner/reference_state.json")
            node_ids = [node["id"] for node in state["nodes"]]
            check(len(node_ids) == len(set(node_ids)), label, "unique_memory_node_ids")
            check(all(relation["source"] in node_ids and relation["target"] in node_ids
                      for relation in state["relations"]), label, "relations_reference_known_nodes")
            check(all(relation["evidence_kind"] in {"visual", "inference", "instruction"}
                      for relation in state["relations"]), label, "relation_evidence_recorded")
            image_steps = {int(p.stem.split("_")[1]) for p in (attempt / "planner").glob("obs_*_front.png")}
            check(all((attempt / "planner" / f"obs_{step:06d}_wrist.png").is_file() for step in image_steps),
                  label, "dual_camera_keyframes_paired")
            row.update(segments=len(starts), keyframe_pairs=len(image_steps),
                       node_annotations=sum(e["kind"] == "annotate_node" for e in events),
                       relation_annotations=sum(e["kind"] == "annotate_relation" for e in events),
                       handoffs=dict(Counter(e["handoff"] for e in ends)),
                       distinct_instructions=len({e["instruction"] for e in starts.values()}),
                       object_nodes=sum(n["kind"] == "object" for n in state["nodes"]))
        else:
            check(all(call["prompt"] == inp["task"] for call in calls), label, "baseline_uses_global_task")
            review_log = attempt/'planner/harness.jsonl'
            check(not review_log.exists() or not any(e['kind']=='action_review' for e in records(review_log)),
                  label,'baseline_zero_review_calls')
            if 'action_review_enabled' in report:
                check(all(report.get(k)==v for k,v in review_metrics([]).items()),label,'baseline_review_metrics_zero')
        rows.append(row)
        paired[index][condition] = (inp, report)

    pairs = []
    for index, conditions in sorted(paired.items()):
        if set(conditions) != {"baseline", "harness"}:
            continue
        (base_input, base), (harness_input, harness) = conditions["baseline"], conditions["harness"]
        identical = all(base_input[key] == harness_input[key] for key in
                        ("task", "weights", "policy_seed", "physical_initial_state_id", "control_budget"))
        check(identical and base["request"] == harness["request"], f"pair_{index:02d}", "paired_conditions")
        pairs.append({"index": index, "request": base["request"], "identical_inputs_and_seed": identical})

    plan = read_plan(root)
    expected = expected_episodes(plan)
    actual = {r["episode"] for r in rows}
    check(actual <= expected, "selection", "reports_belong_to_evaluation_plan")
    complete = actual == expected
    return {"schema": "pamm-artifact-audit/1", "status": "failed" if failures else "passed" if complete else "partial",
            "completed": len(rows), "expected": len(expected), "paired": len(pairs),
            "counts": dict(Counter(row["condition"] for row in rows)),
            "failures": failures, "pairs": pairs, "episodes": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="outputs/pamm")
    parser.add_argument("--strict", action="store_true", help="Require all selected reports")
    args = parser.parse_args()
    root = Path(args.out)
    result = audit(root)
    destination = root / "artifact_audit.json"
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps({k: value for k, value in result.items() if k not in {"episodes", "pairs"}}, ensure_ascii=False))
    if result["failures"] or args.strict and result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
