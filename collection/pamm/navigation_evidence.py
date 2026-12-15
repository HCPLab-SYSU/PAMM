"""Measure actual travel against a physical, clash-cost-free reference."""
from contextlib import contextmanager
import hashlib
import numpy as np


def path_score(reference, actual, arrived):
    if not arrived:
        return None, 'not_arrived'
    if reference is None:
        return None, 'reference_missing'
    if reference <= 1e-6 or actual <= 1e-6:
        return None, 'zero_distance'
    ratio = reference / actual
    if ratio > 1. + 1e-6:
        return None, 'reference_longer_than_actual'
    return float(ratio), None


@contextmanager
def navigation_task(ctrl, goal, facing):
    from .navigation_cost import approach_options, translation_options, path_length
    goal = np.asarray(goal, float)
    start = ctrl.obj_pos('mobilebase0_base')[:2].copy()
    pose = np.asarray(ctrl.env.sim.data.qpos).copy()
    held = getattr(ctrl, '_sticky_body', None)
    planner, path = (translation_options(ctrl, goal, pose=pose, body=held) if facing is None else
                     approach_options(ctrl, goal, facing, pose=pose, body=held))
    reference = path_length(start, path) if path is not None else None
    records = getattr(ctrl, '_navigation_records', [])
    ctrl._navigation_records = records
    row = dict(schema='mm-navigation/1', navigation_id=len(records),
        request_id=getattr(ctrl, '_active_decision_id', None), start=start.tolist(), goal=goal.tolist(),
        facing=None if facing is None else np.asarray(facing).tolist(), held=held,
        reference_qpos_sha256=hashlib.sha256(pose.tobytes()).hexdigest(),
        reference_path=None if path is None else [np.asarray(p).tolist() for p in path],
        reference_length=reference, actual_length=0., arrived=False,
        start_time=float(ctrl.env.sim.data.time))
    ctrl._navigation_active = row
    try:
        yield row
    finally:
        row['end_time'] = float(ctrl.env.sim.data.time)
        row['end'] = ctrl.obj_pos('mobilebase0_base')[:2].tolist()
        row['path_efficiency'], row['path_efficiency_unavailable'] = path_score(
            reference, row['actual_length'], row['arrived'])
        row['rejections'] = getattr(ctrl, 'last_navigation_rejections', [])
        records.append(row)
        ctrl._navigation_active = None
