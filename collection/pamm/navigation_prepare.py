"""Prepare an empty arm without executing a known colliding reset."""
import numpy as np
from .sim_state import preview_motion
from .furniture_guard import FurnitureDisturbance


class PreparationRejected(RuntimeError):
    pass


def preparation_snapshot(ctrl):
    """Evidence from the candidate before transactional restoration."""
    model, data = ctrl.env.sim.model, ctrl.env.sim.data
    contacts = []
    for contact in data.contact[:data.ncon]:
        names = [model.geom_id2name(int(g)) or '' for g in (contact.geom1, contact.geom2)]
        if any(n.startswith(('robot0_', 'mobilebase0_', 'gripper0_')) for n in names):
            contacts.append(dict(pair=names, distance=float(contact.dist)))
    joints = []
    for joint in range(model.njnt):
        if int(model.jnt_qposadr[joint]) not in ctrl.arm_adr:
            continue
        value = float(data.qpos[int(model.jnt_qposadr[joint])])
        lo, hi = map(float, model.jnt_range[joint])
        joints.append(dict(name=model.joint_id2name(joint), value=value,
                           limit_margin=min(value-lo, hi-value)))
    base, eef = ctrl.obj_pos('mobilebase0_base'), ctrl.eef()
    target = None
    rest = getattr(ctrl, '_rest_eef_base', None)
    if rest is not None:
        target = np.r_[base[:2], 0.] + ctrl._base_R()@np.asarray(rest)
        if ctrl.torso_adr is not None and getattr(ctrl, '_rest_torso', None) is not None:
            delta = float(data.qpos[ctrl.torso_adr])-ctrl._rest_torso
            if abs(delta) > .02:
                target[2] += delta
    return dict(base=base.tolist(), eef=eef.tolist(),
        torso=float(data.qpos[ctrl.torso_adr]) if ctrl.torso_adr is not None else None,
        target=target.tolist() if target is not None else None,
        position_error=float(np.linalg.norm(target-eef)) if target is not None else None,
        orientation_error_degrees=float(ctrl.grip_ori_report()[1]), joints=joints,
        contacts=sorted(contacts, key=lambda row: row['distance'])[:20],
        furniture=getattr(ctrl, '_furniture_watch', {}).get('latch'))


def reset_for_navigation(ctrl, max_steps=360):
    """Try the current reset, then one cleared reverse-and-reset transaction.

    Candidates use normal controls and keep the gripper open. The selected
    sequence is executed once; unknown errors and wall limits propagate.
    """
    if ctrl.gripper_holding_anything() or getattr(ctrl, '_sticky_body', None) is not None:
        ctrl.last_navigation_preparation = dict(previews=[], passed=False, reason='holding_interlock')
        return False
    from .carry_clearance import robot_obstacle_penetration, MAX_OBJECT_ARM_PENETRATION
    env = ctrl.env
    report = dict(previews=[], passed=False)

    def sequence(reverse):
        if reverse:
            ctrl.retreat_from_fixture(grip=-1.)
        return bool(ctrl.reset_arm())

    def guarded(reverse):
        positions = {n:ctrl.obj_pos(n+'_main').copy() for n in env.objects}
        original = env.step
        steps = 0
        def check():
            latch = getattr(ctrl, '_furniture_watch', {}).get('latch')
            if latch is not None:
                raise PreparationRejected('furniture_disturbance')
            if robot_obstacle_penetration(ctrl, '__empty__') < -MAX_OBJECT_ARM_PENETRATION:
                raise PreparationRejected('robot_obstacle_collision')
            if any(np.linalg.norm(ctrl.obj_pos(n+'_main')-p) > .025 for n,p in positions.items()):
                raise PreparationRejected('object_disturbed')
        def step(action, *args, **kwargs):
            nonlocal steps
            check()
            if steps >= max_steps:
                raise PreparationRejected('motion_budget')
            steps += 1
            return original(action,*args,**kwargs)
        env.step = step
        try:
            ok = sequence(reverse)
            check()
            return ok, steps
        finally:
            env.step = original

    selected = None
    for reverse in (False, True):
        row = dict(retreat_first=reverse, passed=False)
        with preview_motion(ctrl):
            try:
                row['passed'], row['steps'] = guarded(reverse)
                if not row['passed']:
                    row['reason'] = 'reset_not_converged'
            except (PreparationRejected, FurnitureDisturbance) as exc:
                row['reason'] = str(exc)
            finally:
                row['state'] = preparation_snapshot(ctrl)
        report['previews'].append(row)
        if row['passed']:
            selected = reverse
            break
    ctrl.last_navigation_preparation = report
    if selected is None:
        return False
    try:
        report['passed'], report['actual_steps'] = guarded(selected)
    except (PreparationRejected, FurnitureDisturbance) as exc:
        report['actual_reason'] = str(exc)
        return False
    finally:
        report['actual_state'] = preparation_snapshot(ctrl)
    return report['passed']
