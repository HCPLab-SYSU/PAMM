"""Versioned schema for raw preference components and trajectory outcomes."""
import json
import numpy as np


def failure_boundary(mode, detected_at, dropped_at=None, recovery_started_at=None):
    """Return the detection or recovery boundary and its source. A recorded drop at or before that
    boundary takes precedence.
    """
    if mode is None:
        return -1, 'unknown'
    boundary = recovery_started_at if recovery_started_at is not None else detected_at
    if dropped_at is not None and dropped_at >= 0 and (boundary is None or dropped_at <= boundary):
        return int(dropped_at), 'detected_drop'
    if boundary is not None:
        return int(boundary), 'detected_failure_before_recovery' if recovery_started_at is not None else 'detected_failure_boundary'
    return -1, 'unknown'


def episode_end(success, error=None):
    """Task terminals are distinct from imposed limits and execution exceptions."""
    if success:
        return dict(terminated=True, truncated=False, end_reason="success")
    if error:
        reason = "step_limit" if "StepCap(" in error else "execution_error"
        if "WallTimeLimit(" in error:
            reason = "wall_time_limit"
        if "CarryConflict(" in error:
            reason = "bounded_recovery_stop"
        return dict(terminated=False, truncated=True, end_reason=reason)
    return dict(terminated=True, truncated=False, end_reason="plan_exhausted_partial")


def aligned_next_states(states, final_state, dim=20):
    """dim: state width of the robot (20 PandaOmron, 37 G1-D)."""
    states, final_state = np.asarray(states), np.asarray(final_state)
    if states.ndim != 2 or states.shape[1] != dim or final_state.shape != (dim,):
        raise ValueError(f"Expected T x {dim} states and one final {dim}-vector")
    return np.concatenate((states[1:], final_state[None]), axis=0) if len(states) else states.copy()


def object_execution(names, info, decisions=()):
    result = {}
    homes = dict(zip(names, info.get("per_obj_inside", [])))
    for name in names:
        segments = [s for s in info.get("segments", []) if s.get("obj") == name]
        frames = sum(max(0, s.get("t1", s["t0"])-s["t0"]) for s in segments)
        events = [a for a in info.get("actions", []) if a.get("obj") == name and a.get("fail_mode")]
        details = []
        for event in events:
            segment = next((s for s in segments if s.get('i') is not None and s.get('i') == event.get('i')), {})
            mode = event['fail_mode']
            if segment and segment.get('t1', segment['t0']) == segment['t0']:
                phase = 'not_executed'
            elif mode.startswith('stage_preflight_'):
                phase = 'preflight'
            elif event.get('kind') == 'recovery':
                phase = 'recovery'
            elif mode == 'pick_fail':
                phase = 'pickup'
            elif mode in ('pick_approach_out_of_reach', 'pick_stand_out_of_reach',
                          'pick_posture_unavailable', 'pick_approach_incomplete'):
                phase = 'pregrasp'
            elif mode in ('pick_navigation_failed', 'pick_route_unavailable',
                          'pick_stand_unavailable', 'pick_preparation_unavailable'):
                phase = 'pickup_navigation'
            elif mode in ('place_still_held','stage_held','target_invalid','dropped_in_place'):
                phase = 'placement'
            elif mode in ('place_unreachable','stage_unreachable') and event.get('pick_ok'):
                phase = 'transport_or_placement'
            else:
                phase = 'execution_unknown'
            details.append(dict(reason=mode, phase=phase,
                grasp_attempted=(event.get('pick_evidence') or {}).get('grasp_attempted'),
                observed_frame=event.get('fail_frame', -1),
                frame_evidence=event.get('fail_frame_kind', 'detection_boundary_or_unknown'),
                segment_id=segment.get('segment_id'), start=segment.get('t0'), stop=segment.get('t1'),
                usable=None))
        status = ("homed" if homes.get(name) is True else "not_executed" if not frames else
                  "failed" if events else "unfinished")
        rejected = [dict(decision_index=i, reasons=d['routes'][name].get('reason'))
                    for i, d in enumerate(decisions) if name in d.get('routes', {})
                    and d['routes'][name].get('cost') is None]
        result[name] = dict(status=status, recorded_frames=frames, home=homes.get(name),
                            failure_modes=[a["fail_mode"] for a in events],
                            failure_events=details, quality_review_required=True,
                            decision_indices=[i for i,d in enumerate(decisions) if d.get('selected') == name],
                            route_rejections=rejected,
                            intervals=[dict(start=s['t0'], stop=s.get('t1', s['t0']),
                                            kind=s.get('kind'), segment_id=s.get('segment_id')) for s in segments])
        if info.get('err') and segments and info.get('segments', [])[-1].get('obj') == name:
            last=segments[-1]
            result[name]['failure_events'].append(dict(reason=info['err'], phase='interrupted',
                observed_frame=last.get('t1'), frame_evidence='episode_stop_boundary',
                segment_id=last.get('segment_id'),start=last.get('t0'),stop=last.get('t1'),usable=None))
    return result


def component_arrays(transitions, replay_model=None, include_replay=True, control_action_dtype=None):
    from .preference_labels import canonical_record
    values = [canonical_record(t["reward_components"]) for t in transitions]
    result = {"schema_version": np.array("mm-collection/1.1"),
              "reward_components_json": np.array([json.dumps(v, allow_nan=False) for v in values]),
              "terminal_event": np.array([t["terminal_event"] for t in transitions], dtype=np.float32)}
    if transitions and 'furniture' in transitions[0]:
        result['execution_evidence_json'] = np.array([json.dumps(dict(
            request_id=t.get('request_id'), navigation_id=t.get('navigation_id'),
            phase=t.get('motion_phase'), furniture=t.get('furniture'), transport=t.get('transport'),
            object_travel=t.get('object_travel')),
            allow_nan=False) for t in transitions])
    for key in ("F", "C", "S"):
        result["component_" + key] = np.array([np.nan if v[key] is None else v[key] for v in values], dtype=np.float32)
    if include_replay and transitions and "replay_before" in transitions[0]:
        snapshots = [transitions[0]["replay_before"]] + [t["replay_after"] for t in transitions]
        result.update(replay_states=np.stack([s["state"] for s in snapshots]),
                      replay_controller=np.array([s["controller"] for s in snapshots]),
                      replay_state_spec=np.array(snapshots[0]["state_spec"]),
                      replay_model_json=np.array(json.dumps(replay_model if replay_model is not None
                                                           else transitions[0]["replay_model"])))
    if include_replay and transitions and all("replay_action" in t for t in transitions):
        if control_action_dtype not in (None,'float32','float64'):
            raise ValueError('Unsupported native control action dtype')
        result["replay_actions"] = np.stack([t["replay_action"] for t in transitions]).astype(control_action_dtype or np.float64)
        if control_action_dtype is not None:
            result['control_action_dtype']=np.array(control_action_dtype)
    if include_replay and transitions and all(t.get("replay_step_before") is not None for t in transitions):
        before = [t['replay_step_before'] for t in transitions]
        result['replay_step_states'] = np.stack([s['state'] for s in before])
        result['replay_step_controller'] = np.array([s['controller'] for s in before])
    return result
