"""Operator state showing robot and object poses, planner targets and recent assist outcomes."""
from __future__ import annotations

import json
import math

import numpy as np


def _r(value, digits=3):
    if value is None:
        return None
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_r(v, digits) for v in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), digits)
    return value


def _yaw(quat):
    w, x, y, z = (float(v) for v in quat)
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _elbow_margin(env):
    """Return the elbow's remaining travel to its upper limit in radians."""
    try:
        model, data = env.env.sim.model, env.env.sim.data
        address = int(list(env.ctrl.arm_adr)[3])
        for joint in range(model.njnt):
            if int(model.jnt_qposadr[joint]) == address and model.jnt_limited[joint]:
                return round(float(model.jnt_range[joint, 1]) - float(data.qpos[address]), 3)
    except Exception:
        return None
    return None


def _tries(session, n=6):
    """The background's last retries, one row per distinct attempt (a rerun repeats the same variants)."""
    rows = {}
    for e in session.audit:
        if e.get('event') == 'background_retry':
            key = (e.get('kind'), e.get('failed'), json.dumps(e.get('variant'), sort_keys=True, default=str))
            rows.pop(key, None)
            rows[key] = dict(step=e.get('step'), kind=e.get('kind'), failed=e.get('failed'), variant=e.get('variant'))
    return list(rows.values())[-n:]


def g1d_robot_state(env):
    """Report lift and waist positions, fingertip direction and gripper opening for the active G1-D
    arm.
    """
    from .robots import g1d, g1d_assist as G
    r = G.get_robot(env)
    base, yaw = r.base()
    p, R = r.hand()
    tip = p + G.FINGER_TIP_Z[-1] * R[:, 2]            # the two fingertips' midpoint: on the fingers' axis, past the grasp site
    c, s = math.cos(yaw), math.sin(yaw)
    rel = p[:2] - base
    axis = R[:, 1]
    return dict(_base=base, _tip=tip, base_xy=_r(base), base_yaw_deg=_r(math.degrees(yaw), 1), hand_xyz=_r(p),
                fingertip_xyz=_r(tip), finger_gap_m=_r(r.gap()),
                hand_in_base_frame=_r([c * rel[0] + s * rel[1], -s * rel[0] + c * rel[1], p[2]]),
                torso_height=_r(r.lift()), lift_m=_r(r.lift()), lift_max_m=_r(G.LIFT_MAX),
                waist_deg=_r(math.degrees(r.waist()), 1), waist_max_deg=_r(math.degrees(g1d.WAIST_PITCH_MAX), 1),
                finger_axis_deg=_r(math.degrees(math.atan2(axis[1], axis[0])), 1), fingers_pointing=_r(R[:, 2]),
                gripper_opening_m=_r(r.gap()), holding=env.observer.held, tucked_for_driving=bool(G.tucked(env)),
                arm=r.side, arm_reach_m=None, elbow_margin_rad=None,
                base_moves='forward/back and turn only (no sideways)')


def g1d_object_offsets(position, base, yaw, tip):
    '''Where an object is for the G1-D operator, all in metres: base_forward_m / base_left_m (of its centre, in the base
    frame: how far ahead of and to the left of the base centre), to_fingertip_m (centre to the fingertips' midpoint, 3D).'''
    position, base, tip = np.asarray(position, float), np.asarray(base, float), np.asarray(tip, float)
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = position[:2] - base[:2]
    return dict(base_forward_m=_r(float(c * dx + s * dy)), base_left_m=_r(float(-s * dx + c * dy)),
                to_fingertip_m=_r(float(np.linalg.norm(position - tip))))


def agent_state(session, candidates=False):
    from .assist import SITE, MAX_REACH, _base, hand_local, tucked, stage_target, home_point
    from .tray_geometry import collision_points
    from .asset_semantics import display_name
    env = session.env
    ctrl, data, model = env.ctrl, env.env.sim.data, env.env.sim.model
    from .robots import profile as robot_profile
    g1d_robot = robot_profile.of(env).agent_robot(env)       # None: the PandaOmron fields computed below
    if g1d_robot is not None:
        base, yaw = np.asarray(g1d_robot.pop('_base'), float), math.radians(g1d_robot['base_yaw_deg'])
        tip = np.asarray(g1d_robot.pop('_tip'), float)
    else:
        base, yaw = _base(env)
        hand = np.asarray(data.get_site_xpos(SITE), float)
        left = np.asarray(data.get_body_xpos('gripper0_right_leftfinger'), float)
        right = np.asarray(data.get_body_xpos('gripper0_right_rightfinger'), float)
        axis = right[:2] - left[:2]
        torso = None
        try:
            torso = float(data.qpos[model.jnt_qposadr[model.joint_name2id('mobilebase0_joint_torso_height')]])
        except Exception:
            pass
    held = env.observer.held
    objects = {}
    for name, spec in env.specs.items():
        state = env.states.get(name, {})
        position = np.asarray(ctrl.obj_pos(name + '_main'), float)
        quat = data.body_xquat[model.body_name2id(name + '_main')]
        try:
            cloud = collision_points(env.env, name)
            size, top = cloud.max(0) - cloud.min(0), float(cloud[:, 2].max())
        except Exception:
            size, top = None, None
        try:
            home_xy = np.asarray(home_point(env, name), float)
        except Exception:
            home_xy = None
        home_check = None
        if not state.get('home') and held != name:
            try:
                from .home_status import evaluate_home
                planner = env.planner
                status = evaluate_home(planner.ctrl.env, name, planner.fixtures[spec['home']], spec['home'])
                geometry = status.detail.get('geometry') or {}
                home_check = dict(state=status.state, reason=status.reason,
                                  **{k: geometry.get(k) for k in ('footprint_inside', 'envelope_inside', 'contact',
                                                                  'height_ok', 'clear', 'overlap_diagnostics')
                                     if k in geometry},
                                  resting_on=status.detail.get('resting_on'))
            except Exception as exc:
                home_check = dict(error=repr(exc)[:120])
        objects[name] = dict(
            display_name=display_name(spec.get('asset_variant'), spec.get('asset')), asset=spec.get('asset'),
            group=spec.get('group'), home=spec.get('home'), at_home=bool(state.get('home')),
            held=held == name, position=_r(position), yaw_deg=_r(math.degrees(_yaw(quat)), 1),
            size_xyz=_r(size), top_z=_r(top), support=state.get('support'), support_z=_r(state.get('support_z')),
            stable=state.get('stable'), on_floor=bool(position[2] < .30),
            distance_from_base=_r(float(np.linalg.norm(position[:2] - base))),
            home_point=_r(home_xy), home_check=home_check, fragile=spec.get('fragile'), hazard=spec.get('hazard'))
        if g1d_robot is not None:
            objects[name].update(g1d_object_offsets(position, base, yaw, tip))
    request = getattr(env, '_request', None)
    context = env.interaction_context() if hasattr(env, 'interaction_context') else {}
    stage = None
    if request is not None and request[0] == 'stage':
        point, source = stage_target(env, request[1])
        stage = dict(target=_r(point), source=source)
    homed, total = session._homed()
    result = dict(
        schema='mm-agent-state/1', session=session.id, step=session.step_number, branch=session.branch_id,
        paused=session.paused, finished=session.finished, success=bool(getattr(env, '_terminated', False)),
        homed=homed, objects_total=total, operator=session.operator,
        operator_kind=getattr(session, 'operator_kind', 'human'),
        robot=g1d_robot if g1d_robot is not None else dict(base_xy=_r(base), base_yaw_deg=_r(math.degrees(yaw), 1), hand_xyz=_r(hand),
                   hand_in_base_frame=_r(hand_local(env)), torso_height=_r(torso),
                   finger_axis_deg=_r(math.degrees(math.atan2(axis[1], axis[0])), 1),
                   gripper_opening_m=_r(float(np.linalg.norm(right - left))), holding=held,
                   tucked_for_driving=bool(tucked(env)), arm_reach_m=MAX_REACH,
                   elbow_margin_rad=_elbow_margin(env)),
        planner_request=dict(kind=request[0], object=request[1]) if request else None,
        planned_stand=_r(context.get('stand')), stage=stage, objects=objects,
        recommendation=session._recommendation(), running_assist=(session.assist.describe()
                                                                  if session.assist is not None else None),
        last_assist=session.last_assist,
        background=getattr(session, 'background', None) or getattr(session, 'last_background', None),
        failed_step_started_at=((getattr(session, 'background', None) or getattr(session, 'last_background', None)
                                 or {}).get('failed_step_started_at')
                                if ((getattr(session, 'background', None) or getattr(session, 'last_background', None)
                                     or {}).get('failed_step_started_at') is not None)
                                else (getattr(session, '_assist_origin', None) or {}).get('step')),
        background_tries=_tries(session),
        # where each recent step started on this branch's history (rewind there to redo it differently)
        assist_starts=session.lineage_assist_starts() if hasattr(session, 'lineage_assist_starts') else [],
        landmarks=[dict(step=r['step'], kind=r['kind'], obj=r.get('obj'), label=r.get('label'))
                   for r in getattr(session.branch, 'landmarks', [])[-12:]],
        steps_left=(int(env.max_steps) - session.step_number) if getattr(env, 'max_steps', None) else None)
    if candidates and request is not None and not held:
        try:
            from .grasp_candidates import grasp_candidates
            name = request[1]
            result['grasp_candidates'] = [{k: _r(v, 4) for k, v in row.items()} for row in
                                          grasp_candidates(env.env, name, support_z=env.states[name].get('support_z'))[:5]]
        except Exception as exc:
            result['grasp_candidates_error'] = repr(exc)[:200]
    return result
