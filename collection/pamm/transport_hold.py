"""One base-relative carry target across waypoints, with bounded drift detection."""
from copy import deepcopy
import numpy as np

SCHEMA = 'mm-transport-hold/1'
POSITION_LIMIT = .05
ANGLE_LIMIT = .35
PERSISTENT_STEPS = 10
HARD_POSITION_LIMIT = .10
HARD_ANGLE_LIMIT = 1.5
CARRY_YAW_LIMIT = .35


class TransportDrift(RuntimeError):
    pass


def capture(ctrl, body, reason):
    rotation = np.asarray(ctrl._base_R()).reshape(3, 3)
    site = np.asarray(ctrl.env.sim.data.get_site_xmat('gripper0_right_grip_site')).reshape(3, 3)
    ctrl._transport_anchor = dict(schema=SCHEMA, body=body, reason=reason,
        position=(rotation.T@(ctrl.eef()-ctrl.obj_pos('mobilebase0_base'))).tolist(),
        rotation=(rotation.T@site).tolist(), captured_time=float(ctrl.env.sim.data.time),
        deviations=0, max_position_error=0., max_angle_error=0., stop=None, last=None)
    return ctrl._transport_anchor


def target(ctrl, body):
    anchor = getattr(ctrl, '_transport_anchor', None)
    if anchor is None or anchor['body'] != body:
        anchor = capture(ctrl, body, 'first_transport')
    return np.asarray(anchor['position']), np.asarray(anchor['rotation'])


def observe(ctrl, position_error, angle_error):
    anchor = getattr(ctrl, '_transport_anchor', None)
    if anchor is None:
        return
    if anchor['stop'] is not None:
        raise TransportDrift(str(anchor['stop']))
    outside = position_error > POSITION_LIMIT or angle_error > ANGLE_LIMIT
    anchor['deviations'] = anchor['deviations']+1 if outside else 0
    anchor['max_position_error'] = max(anchor['max_position_error'], float(position_error))
    anchor['max_angle_error'] = max(anchor['max_angle_error'], float(angle_error))
    anchor['last'] = dict(position_error=float(position_error), angle_error=float(angle_error),
                          phase=list(getattr(ctrl, '_motion_stack', [])))
    if (not np.isfinite([position_error, angle_error]).all() or
            position_error > HARD_POSITION_LIMIT or angle_error > HARD_ANGLE_LIMIT or
            anchor['deviations'] >= PERSISTENT_STEPS):
        anchor['stop'] = dict(reason='transport_pose_drift', **anchor['last'],
                             consecutive_steps=anchor['deviations'])
        events = getattr(ctrl, '_transport_stops', None)
        if events is None:
            ctrl._transport_stops = events = []
        events.append(dict(body=anchor['body'], **anchor['stop']))
        # Called before the next action, after the preceding state was recorded.
        raise TransportDrift(str(anchor['stop']))


def limit_base_motion(ctrl, action, position_error, angle_error):
    """Pause base motion near the error boundary while the arm catches up."""
    fraction = max(position_error/POSITION_LIMIT, angle_error/ANGLE_LIMIT)
    scale = min(1., max(0., 2.*(1.-fraction)))
    action[ctrl.bb0:ctrl.bb1] *= scale
    action[ctrl.bb0+2] = np.clip(action[ctrl.bb0+2], -CARRY_YAW_LIMIT, CARRY_YAW_LIMIT)


def frame_evidence(ctrl):
    return deepcopy(getattr(ctrl, '_transport_anchor', None))
