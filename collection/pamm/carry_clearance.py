"""Check held-object clearance before tucking the arm."""
import numpy as np
from .sim_state import preview_motion
from .furniture_guard import FurnitureDisturbance

MAX_OBJECT_ARM_PENETRATION = .002


class CarryClearanceError(RuntimeError):
    pass


def object_arm_penetration(ctrl, body):
    prefix = body.removesuffix('_main') + '_'
    model, data = ctrl.env.sim.model, ctrl.env.sim.data
    deepest = 0.
    for contact in data.contact[:int(data.ncon)]:
        names = [model.geom_id2name(int(g)) or '' for g in (contact.geom1, contact.geom2)]
        if any(n.startswith(prefix) for n in names) and any(n.startswith('robot0_') for n in names):
            deepest = min(deepest, float(contact.dist))
    return deepest


def carry_cycle(ctrl, retreat_first):
    if retreat_first:
        ctrl.retreat_from_fixture()
    return ctrl.tuck_for_carry()


def robot_obstacle_penetration(ctrl, held_body):
    """Include upper arm and gripper against furniture, excluding grasp contact."""
    prefix = held_body.removesuffix('_main') + '_'
    model, data = ctrl.env.sim.model, ctrl.env.sim.data
    deepest = 0.
    robot_prefixes = ('robot0_', 'mobilebase0_', 'gripper0_')
    for contact in data.contact[:int(data.ncon)]:
        names = [model.geom_id2name(int(g)) or '' for g in (contact.geom1, contact.geom2)]
        robot = [n.startswith(robot_prefixes) for n in names]
        if robot[0] == robot[1]:
            continue
        other = names[1] if robot[0] else names[0]
        if other.startswith(prefix) or 'floor' in other:
            continue
        deepest = min(deepest, float(contact.dist))
    return deepest


def check_clearance(ctrl, body, object_depth=None, prefix=''):
    if object_depth is None:
        object_depth = object_arm_penetration(ctrl, body)
    if object_depth < -MAX_OBJECT_ARM_PENETRATION:
        raise CarryClearanceError(prefix+'object_arm_collision')
    if robot_obstacle_penetration(ctrl, body) < -MAX_OBJECT_ARM_PENETRATION:
        raise CarryClearanceError(prefix+'robot_obstacle_collision')


def verified_tuck(ctrl, body, max_preview_steps=240):
    """Preview the tuck at the current pose and after retreating."""
    env = ctrl.env
    report = dict(body=body, previews=[])
    selected = None
    for retreat in (False, True):
        with preview_motion(ctrl):
            others = {n: ctrl.obj_pos(n+'_main').copy() for n in env.objects
                      if n != body.removesuffix('_main')}
            drawers = [(fx, ctrl.slide_open_frac(fx)) for fx in env.fixtures.values()
                       if type(fx).__name__ == 'Drawer']
            steps, deepest = 0, 0.
            original = env.step
            def check():
                nonlocal deepest
                deepest = min(deepest, object_arm_penetration(ctrl, body))
                check_clearance(ctrl, body, object_depth=deepest)
                if any(np.linalg.norm(ctrl.obj_pos(n+'_main')-pos) > .025 for n, pos in others.items()):
                    raise CarryClearanceError('other_object_disturbed')
                if any(abs(ctrl.slide_open_frac(fx)-fraction) > .035 for fx, fraction in drawers):
                    raise CarryClearanceError('drawer_disturbed')
            def step(action):
                nonlocal steps
                check()  # Includes the preceding step's attachment update.
                if steps >= max_preview_steps:
                    raise CarryClearanceError('motion_budget')
                steps += 1
                return original(action)
            env.step = step
            row = dict(retreat_first=retreat, passed=False)
            try:
                radius = carry_cycle(ctrl, retreat)
                check()
                row.update(passed=True, radius=float(radius))
            except (CarryClearanceError, FurnitureDisturbance) as exc:
                row['reason'] = str(exc)
            finally:
                from copy import deepcopy
                row['furniture'] = deepcopy(getattr(ctrl, '_furniture_watch', {}).get('latch'))
                env.step = original
            row.update(steps=steps, deepest_contact=deepest,
                       robot_obstacle_contact=robot_obstacle_penetration(ctrl,body))
        report['previews'].append(row)
        if row['passed']:
            selected = retreat
            break
    ctrl.last_carry_clearance = report
    if selected is None:
        raise CarryClearanceError('carry_clearance_unavailable')
    callback = ctrl.on_step
    def guarded(action):
        if callback is not None:
            callback(action)
        check_clearance(ctrl, body, prefix='actual_')
    # Keep preview callbacks disabled when this runs inside a larger preview.
    if callback is not None:
        ctrl.on_step = guarded
    try:
        radius = carry_cycle(ctrl, selected)
        check_clearance(ctrl, body, prefix='actual_')
        from .transport_hold import capture
        capture(ctrl, body, 'verified_tuck')
        report['actual'] = dict(retreat_first=selected, passed=True, radius=float(radius))
        return radius
    finally:
        ctrl.on_step = callback
