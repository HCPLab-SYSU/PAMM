"""Estimate two-leg geodesic costs from candidate grasp and carry poses."""
import math
import numpy as np
from .collision_nav import TranslationPlanner


def path_length(start, path):
    if path is None:
        return math.inf
    return sum(float(np.linalg.norm(b-a)) for a, b in zip(
        [np.asarray(start)] + [np.asarray(p) for p in path[:-1]], [np.asarray(p) for p in path]))


def translation_options(ctrl, goal, pose=None, body=None):
    """Use the same validated turn alternatives as collision_nav._translate."""
    initial = TranslationPlanner(ctrl, goal, qpos_override=pose, held_body=body)
    route = initial.plan()
    if route is not None:
        return initial, route
    bid = initial.model.body_name2id('mobilebase0_base')
    rotation = initial.fk.xmat[bid].reshape(3, 3)
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    bearing = math.atan2(goal[1]-initial.base[1], goal[0]-initial.base[0])
    turns = [(bearing-yaw+math.pi) % (2*math.pi)-math.pi, math.pi/2, -math.pi/2, math.pi]
    for turn in turns:
        if abs(turn) < .08 or not initial.turn_clear(turn):
            continue
        candidate = TranslationPlanner(ctrl, goal, yaw_offset=turn, qpos_override=pose, held_body=body)
        route = candidate.plan()
        if route is not None:
            return candidate, route
    return initial, None


def approach_options(ctrl, goal, facing, pose=None, body=None, failures=None):
    """Predict navigate's facing approach, including its preparation segment."""
    from .collision_nav import facing_candidates
    if np.linalg.norm(np.asarray(facing)-np.asarray(goal)) < .05:
        return translation_options(ctrl, goal, pose=pose, body=body)
    for candidate in facing_candidates(ctrl, goal, facing, qpos_override=pose,
                                       held_body=body, failures=failures):
        return candidate['planner'], candidate['path']
    return None, None


def destination_stands(ctrl, destination, fixture=None):
    """Shared ordered destination candidates; geometry remains read-only."""
    from .scene_placement import LayoutSampler
    stands = []
    if fixture is None:
        # Admission already physically reached this container. Prefer that
        # stand when its complete pose/model/settings signature still matches;
        # current held geometry and route are checked by the caller as usual.
        from .admitted_pose import valid_entry
        for body, entry in getattr(ctrl, 'spawn_stands', {}).items():
            if (body.startswith('c_') and
                    np.linalg.norm(ctrl.obj_pos(body)[:2]-np.asarray(destination)[:2]) < .04 and
                    valid_entry(ctrl, body, entry)):
                stands.append(np.asarray(entry['stand']))
                break
    if fixture is not None:
        stand = ctrl._drawer_stand_xy(fixture)
        if stand is not None:
            stands.append(np.asarray(stand))
    sampler = LayoutSampler(ctrl.env, ctrl, list(getattr(ctrl, '_semantic_specs', {}).values()))
    for stand in sampler.stands(np.asarray(destination)[:2]):
        if all(np.linalg.norm(stand-other) >= .10 for other in stands):
            stands.append(stand)
        if len(stands) >= 4:
            break
    return stands


def choose_destination_stand(ctrl, destination, fixture=None):
    """Choose a facing-feasible stand before any recorded navigation starts."""
    failures = []
    for stand in destination_stands(ctrl, destination, fixture):
        _, route = approach_options(ctrl, stand, np.asarray(destination)[:2], failures=failures)
        if route is not None:
            ctrl.last_destination_plan = dict(stand=stand.tolist(), facing=np.asarray(destination)[:2].tolist(),
                                              rejections=failures)
            return stand
    ctrl.last_destination_plan = dict(stand=None, facing=np.asarray(destination)[:2].tolist(), rejections=failures)
    return None


def held_pose(ctrl, body, stand, arrival_pose=None):
    """Solve grasp then lift in copied MjData, preserving native object offset."""
    import mujoco
    m = ctrl.env.sim.model
    native = m._model
    fk = mujoco.MjData(native)
    fk.qpos[:] = ctrl.env.sim.data.qpos if arrival_pose is None else arrival_pose
    base_id = m.body_name2id("mobilebase0_base")
    site_id = m.site_name2id("gripper0_right_grip_site")
    mujoco.mj_forward(native, fk)
    delta = np.linalg.solve(ctrl._base_jac(), np.asarray(stand)-fk.xpos[base_id, :2])
    fk.qpos[ctrl.bf] += delta[0]
    fk.qpos[ctrl.bs] += delta[1]
    mujoco.mj_forward(native, fk)
    # Keep native wrist orientation; only arm hinge joints may solve the target.
    joint_ids = [j for j in range(m.njnt) if int(m.jnt_qposadr[j]) in ctrl.arm_adr
                 and (m.joint_id2name(j) or "").startswith("robot0_joint")]
    if not joint_ids:
        return None, "arm_joint_mapping_unavailable"
    qids = np.array([int(m.jnt_qposadr[j]) for j in joint_ids])
    dofs = np.array([int(m.jnt_dofadr[j]) for j in joint_ids])
    reference_rotation = fk.site_xmat[site_id].reshape(3, 3).copy()
    position = ctrl.obj_pos(body).copy()
    target = position + [0, 0, -.02]
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))

    def solve(goal):
        for _ in range(100):
            mujoco.mj_forward(native, fk)
            rotation = fk.site_xmat[site_id].reshape(3, 3)
            rotation_error = .5 * sum(np.cross(rotation[:, i], reference_rotation[:, i]) for i in range(3))
            error = np.r_[goal-fk.site_xpos[site_id], rotation_error]
            if np.linalg.norm(error[:3]) < .012 and np.linalg.norm(error[3:]) < .08:
                return True
            mujoco.mj_jacSite(native, fk, jp, jr, site_id)
            jac = np.vstack((jp[:, dofs], jr[:, dofs]))
            step = jac.T @ np.linalg.solve(jac @ jac.T + np.eye(6)*.002, error)
            fk.qpos[qids] += np.clip(step, -.10, .10)
            for j, q in zip(joint_ids, qids):
                if m.jnt_limited[j]:
                    fk.qpos[q] = np.clip(fk.qpos[q], *m.jnt_range[j])
        return False

    if not solve(target):
        return None, "grasp_pose_kinematically_unreachable"
    grasp_eef = fk.site_xpos[site_id].copy()
    if not solve(target + [0, 0, .12]):
        return None, "lift_pose_kinematically_unreachable"
    radius = 0.3
    lifted = fk.site_xpos[site_id].copy()
    base = fk.xpos[base_id, :2].copy()
    vector = lifted[:2]-base
    if radius > 0 and np.linalg.norm(vector) > radius:
        tuck = np.r_[base+vector/np.linalg.norm(vector)*radius, lifted[2]+.12]
        if not solve(tuck):
            return None, "carry_tuck_kinematically_unreachable"
    adr = ctrl._obj_qadr(body)
    if adr is None:
        return None, "object_free_joint_missing"
    fk.qpos[adr:adr+3] = position + fk.site_xpos[site_id]-grasp_eef
    return fk.qpos.copy(), None


def merge_recorded_held_pose(ctrl, body, recorded):
    """Use admitted robot/object pose while preserving current furniture/other objects."""
    m = ctrl.env.sim.model
    recorded = np.asarray(recorded, float)
    if recorded.shape != ctrl.env.sim.data.qpos.shape:
        raise ValueError("Admitted pose model mismatch")
    pose = ctrl.env.sim.data.qpos.copy()
    for joint in range(m.njnt):
        name = m.joint_id2name(joint) or ""
        if name.startswith(("robot0_", "mobilebase0_", "gripper0_")):
            adr = int(m.jnt_qposadr[joint])
            size = 7 if m.jnt_type[joint] == 0 else 4 if m.jnt_type[joint] == 1 else 1
            pose[adr:adr+size] = recorded[adr:adr+size]
    adr = ctrl._obj_qadr(body)
    pose[adr:adr+7] = recorded[adr:adr+7]
    return pose


def two_leg_cost(ctrl, body, grasp_stands, home_stands, admitted=None, home_facing=None):
    start = ctrl.obj_pos("mobilebase0_base")[:2].copy()
    best, failures, detail = None, [], []
    for stand in grasp_stands:
        first, approach = approach_options(ctrl, stand, ctrl.obj_pos(body)[:2], failures=detail)
        if approach is None:
            failures.append("approach_route_unavailable")
            continue
        exit_path = []
        pose_source = "read_only_grasp_lift_ik"
        if admitted and admitted.get("held_pick_qpos") and admitted.get("held_exit_qpos"):
            pick_pose = merge_recorded_held_pose(ctrl, body, admitted["held_pick_qpos"])
            pose = merge_recorded_held_pose(ctrl, body, admitted["held_exit_qpos"])
            endpoint = TranslationPlanner(ctrl, stand, qpos_override=pose, held_body=body).base.copy()
            exit_planner = TranslationPlanner(ctrl, endpoint, qpos_override=pick_pose, held_body=body)
            exit_path = exit_planner.plan()
            if exit_path is None:
                failures.append("admitted_pick_exit_blocked")
                detail.append(dict(stage='pick_exit', collision=getattr(exit_planner, 'last_collision', None),
                                   start=exit_planner.base.tolist(), goal=endpoint.tolist()))
                continue
            pose_source, reason = "admitted_physical_pick_pose_read_only_route", None
        else:
            pose, reason = held_pose(ctrl, body, stand, arrival_pose=first.qpos)
        if pose is None:
            failures.append(reason)
            continue
        for destination in home_stands:
            carry, route = (translation_options(ctrl, destination, pose=pose, body=body)
                            if home_facing is None else approach_options(ctrl, destination,
                                home_facing, pose=pose, body=body, failures=detail))
            if route is None:
                failures.append("carry_route_unavailable")
                continue
            first_cost = path_length(start, approach)
            second_cost = path_length(stand, exit_path+list(route))
            candidate = dict(cost=first_cost+second_cost, approach_cost=first_cost, carry_cost=second_cost,
                grasp_stand=np.asarray(stand).tolist(), home_stand=np.asarray(destination).tolist(),
                approach_path=[np.asarray(p).tolist() for p in approach],
                carry_path=[np.asarray(p).tolist() for p in exit_path+list(route)], pose_source=pose_source)
            candidate["grasp_base_yaw"] = float(pose[ctrl.byaw])
            if best is None or candidate["cost"] < best["cost"]:
                best = candidate
    return best or dict(cost=None, reason=sorted(set(failures)) or ["no_compatible_stands"],
                       rejection_details=detail)
