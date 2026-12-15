"""Translate an object stage position into the physical gripper placement goal."""
import numpy as np
from .placement_geometry import counter_placement_clear


def bind_released_pick_stand(ctrl, body):
    """Bind the next pickup stand to the released object pose."""
    from .admitted_pose import signature
    ctrl._planned_pick_route = None
    ctrl.spawn_stands = getattr(ctrl, 'spawn_stands', {})
    entry = dict(object_xy=ctrl.obj_pos(body)[:2].tolist(),
        stand=ctrl.obj_pos('mobilebase0_base')[:2].tolist(),
        pose_signature=signature(ctrl, body))
    ctrl.spawn_stands[body] = entry
    return entry


def navigate_to_counter(ctrl, target, preferred_stand):
    """Recheck a geometric stage stand using the actual carried arm/object.

    The sampler checks a rest arm; a carried object may collide at that same
    station. Keep the preferred stand first, then at most three alternatives
    from the shared destination sampler, all checked before any navigation.
    """
    from .navigation_cost import destination_stands, approach_options
    facing = np.asarray(target)[:2]
    if np.linalg.norm(ctrl.obj_pos('mobilebase0_base')[:2]-facing) <= .60:
        return True, 0.
    ctrl.retreat_from_fixture()
    stands = [np.asarray(preferred_stand)] if preferred_stand is not None else []
    for alternative in destination_stands(ctrl,target):
        if all(np.linalg.norm(alternative-other) >= .10 for other in stands):
            stands.append(alternative)
        if len(stands) >= 4:
            break
    rows=[]
    for stand in stands:
        failures=[]
        _,path=approach_options(ctrl,stand,facing,failures=failures)
        rows.append(dict(stand=stand.tolist(),available=path is not None,rejections=failures))
        ctrl.last_stage_destination=dict(preferred=None if preferred_stand is None else
            np.asarray(preferred_stand).tolist(),target=np.asarray(target).tolist(),candidates=rows)
        if path is not None:
            return ctrl.nav_to_xy(stand,grip=1.,facing=facing)
    return False, 0.


def counter_eef_target(ctrl, body, target, surface_at):
    """Preserve the live attachment offset and place the current shape above support.

    Stage candidates denote object reference positions. ArmController.place
    consumes an EEF goal and commands goal_z + .01 before release, just as in
    tray_geometry.place_target. Re-evaluate after approach changes the pose.
    """
    target = np.asarray(target, float)
    surface = surface_at(target[:2])
    if surface is None:
        return None
    points = np.asarray(ctrl.env.fixtures[surface].get_ext_sites(all_points=True,relative=False))
    top = float(points[:,2].max())
    object_position = np.asarray(ctrl.obj_pos(body))
    bottom, _ = ctrl._obj_z_abs(body)
    eef = np.asarray(ctrl.eef())
    goal = eef.copy()
    goal[:2] += target[:2]-object_position[:2]
    goal[2] += top+.008-float(bottom)-.01
    return goal


def place_on_counter(ctrl, body, target, surface_at, hold_guard=None):
    """Place the object and verify its final XY position."""
    def retarget():
        return counter_eef_target(ctrl,body,target,surface_at)
    goal = retarget()
    if goal is None:
        return 'target_invalid'
    result = ctrl.place(body,goal,home_fixture=None,hold_guard=hold_guard,retarget=retarget,
        extra_withdrawal=False, stop_release_when_supported=True,
        release_guard=lambda: counter_placement_clear(
            ctrl.env,body,ctrl.obj_pos(body)[:2],surface_at))
    if result in (None, 'held') and getattr(ctrl,'_sticky_body',None) is None:
        return None if finish_counter_release(ctrl,body) else 'held'
    return result


def finish_counter_release(ctrl, body):
    """Clear supported rim contact with an open-gripper withdrawal."""
    from .release_verify import gripper_contacts, finish_open_release, support_evidence
    if getattr(ctrl,'_sticky_body',None) is not None:
        return False
    if (gripper_contacts(ctrl,body)==0 and
            getattr(ctrl,'last_release',{}).get('released') is True and support_evidence(ctrl,body)):
        return True
    if not finish_open_release(ctrl,body):
        return False
    if gripper_contacts(ctrl,body)>0:
        ctrl.last_release=dict(body=body,released=None,reason='counter_finger_separation_unconfirmed')
        return False
    return True
