"""Augment initial scene poses before recording."""
import numpy as np


def perturb_robot_room(ctrl, tidy_names, rng, tries=64):
    """Sample the whole room bounding box and yaw, reject collision/disconnection.

    Geometry and path previews use copied MjData. Only an accepted robot qpos is
    committed; objects, velocities and clocks are not stepped or repaired.
    """
    from .collision_nav import TranslationPlanner
    from .scene_placement import geom_bounds
    env = ctrl.env
    m, d = env.sim.model, env.sim.data
    bounds = [geom_bounds(m, d, gid) for gid in range(m.ngeom)
              if "floor" in (m.geom_id2name(gid) or "").lower()]
    if not bounds:
        raise ValueError("Cannot identify room floor bounds for robot augmentation")
    lo = np.min([b[0, :2] for b in bounds], axis=0)
    hi = np.max([b[1, :2] for b in bounds], axis=0)
    stands = [ctrl._free_stand_near(ctrl.obj_pos(n + "_main")[:2]) for n in tidy_names]
    if any(s is None for s in stands):
        return False, {"reason": "missing_grasp_stand", "attempts": 0}
    before = d.qpos.copy()
    yaw0 = float(d.qpos[ctrl.byaw])
    for attempt in range(1, tries + 1):
        xy = rng.uniform(lo, hi)
        yaw = float(rng.uniform(-np.pi, np.pi))
        candidate = None
        for stand in stands:
            planner = TranslationPlanner(ctrl, stand, at_xy=xy, yaw_offset=yaw-yaw0)
            if not planner.exact_clear(xy) or planner.plan() is None:
                break
            candidate = planner.qpos
        else:
            indices = [ctrl.bf, ctrl.bs, ctrl.byaw]
            d.qpos[indices] = candidate[indices]
            env.sim.forward()
            mask = np.ones(len(before), dtype=bool)
            mask[indices] = False
            if not np.array_equal(d.qpos[mask], before[mask]):
                raise RuntimeError("Robot augmentation modified nonrobot state")
            return True, {"attempts": attempt, "xy": xy.tolist(), "yaw": yaw,
                          "bounds": [lo.tolist(), hi.tolist()]}
    return False, {"reason": "no_collision_free_connected_pose", "attempts": tries}


def random_spawn(ctrl, tidy_names, rng, tries=40):
    """Sample a collision-free base pose and heading with a route to every object's pickup stance."""
    from .collision_nav import TranslationPlanner
    env = ctrl.env
    d = env.sim.data
    grid, lo, res, nx, ny = ctrl._build_nav_grid()
    free = np.argwhere(~np.asarray(grid, bool))
    if not len(free):
        return False, {"reason": "no_free_floor"}
    stands = [ctrl._free_stand_near(ctrl.obj_pos(n + "_main")[:2]) for n in tidy_names]
    if any(s is None for s in stands):
        return False, {"reason": "missing_grasp_stand"}
    before = d.qpos.copy()
    yaw0 = float(d.qpos[ctrl.byaw])
    order = rng.permutation(len(free))
    checked = 0
    for index in order[:tries * 4]:
        gy, gx = free[index]
        xy = lo + (np.array([gx, gy]) + .5) * res + rng.uniform(-res / 2, res / 2, 2)
        if any(ctrl._plan_path_astar(xy, np.asarray(stand, float)[:2]) is None for stand in stands):
            continue
        checked += 1
        yaw = float(rng.uniform(-np.pi, np.pi))
        planner = TranslationPlanner(ctrl, xy, at_xy=xy, yaw_offset=yaw - yaw0)
        if not planner.exact_clear(xy):
            if checked >= tries:
                break
            continue
        indices = [ctrl.bf, ctrl.bs, ctrl.byaw]
        d.qpos[indices] = planner.qpos[indices]
        env.sim.forward()
        mask = np.ones(len(before), dtype=bool)
        mask[indices] = False
        if not np.array_equal(d.qpos[mask], before[mask]):
            raise RuntimeError("Robot spawn modified nonrobot state")
        actual = np.asarray(ctrl.obj_pos("mobilebase0_base"), float)[:2]
        return True, {"mode": "random_floor", "xy": actual.tolist(), "yaw": yaw, "checked": checked,
                      "nearest_object_m": float(min(np.linalg.norm(actual - np.asarray(ctrl.obj_pos(n + "_main"))[:2])
                                                    for n in tidy_names))}
        if checked >= tries:
            break
    return False, {"reason": "no_collision_free_connected_pose", "checked": checked}
