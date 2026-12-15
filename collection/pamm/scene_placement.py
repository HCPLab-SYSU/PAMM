"""Sample supported object footprints beside physically reachable workspace edges.

This runs before recording. Position proposals keep the sampled object rotation,
scale and support height; motion previews execute the collection controller and
are fully restored before the episode starts.
"""
from __future__ import annotations

import math
import numpy as np

from pamm.placement_geometry import object_bounds, corners, separated
from pamm.sim_state import preview_motion


def geom_bounds(model, data, gid):
    center = np.asarray(data.geom_xpos[gid], float)
    rotation = np.asarray(data.geom_xmat[gid], float).reshape(3, 3)
    kind = int(model.geom_type[gid])
    if kind == 7:
        mid = int(model.geom_dataid[gid])
        first, count = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
        vertices = np.asarray(model.mesh_vert[first:first + count], float) @ rotation.T + center
        return np.array([vertices.min(0), vertices.max(0)])
    size = np.asarray(model.geom_size[gid], float)
    if kind == 6:
        half = np.abs(rotation) @ size
    elif kind == 2:
        half = np.repeat(size[0], 3)
    elif kind in (3, 5):
        half = np.abs(rotation[:, 2]) * size[1] + size[0]
    else:
        half = np.repeat(float(model.geom_rbound[gid]), 3)
    return np.array([center - half, center + half])


def footprint_clear(bounds, occupied, obstacles, gap=0.12, obstacle_gap=0.08):
    return (all(separated(bounds, other, gap) for other in occupied)
            and all(separated(bounds, other, obstacle_gap) for other in obstacles))


def surface_candidates(fixture, original, spacing=0.10):
    """Sample the full support surface, including island edges."""
    vertices = np.asarray(fixture.get_ext_sites(all_points=True, relative=False), float)
    lo, hi = vertices[:, :2].min(0), vertices[:, :2].max(0)
    counts = np.maximum(2, np.ceil((hi - lo) / spacing).astype(int) + 1)
    points = [np.asarray(original, float)]
    points += [np.array([x, y]) for x in np.linspace(lo[0], hi[0], counts[0])
               for y in np.linspace(lo[1], hi[1], counts[1])]
    return sorted(points, key=lambda p: float(np.linalg.norm(p - original)))


def _source_surface(env, ctrl, name):
    from robocasa.utils.object_utils import point_in_fixture
    position = ctrl.obj_pos(name + "_main")
    cfg = next(c for c in env.object_cfgs if c["name"] == name)
    fixture = cfg["placement"]["fixture"]
    if isinstance(fixture, str):
        fixture = env.fixtures[fixture]
    if not point_in_fixture(position, fixture, only_2d=True):
        raise ValueError(f"{name} is not on its configured support {fixture.name}")
    return fixture


# Cache collision-free stances by target position, model and furniture and torso joint positions quantized to 0.02.
_FEASIBLE_STANDS = {}
_STATIC_MASK = {}


def _state_key(sampler):
    model = sampler.m._model
    mask = _STATIC_MASK.get(id(model))
    if mask is None:
        m, ctrl = sampler.m, sampler.ctrl
        mask = np.ones(m.nq, bool)
        loose = tuple(name + "_" for name in sampler.env.objects)
        for j in range(m.njnt):
            if int(m.jnt_type[j]) == 0 and (m.body_id2name(int(m.jnt_bodyid[j])) or "").startswith(loose):
                adr = int(m.jnt_qposadr[j])
                mask[adr:adr + 7] = False
            elif (m.joint_id2name(j) or "").startswith("gripper0_"):
                mask[int(m.jnt_qposadr[j])] = False
        for adr in (ctrl.bf, ctrl.bs, ctrl.byaw, *np.atleast_1d(ctrl.arm_adr)):
            mask[int(adr)] = False
        _STATIC_MASK.clear()
        _STATIC_MASK[id(model)] = mask
    return id(model), np.round(np.asarray(sampler.d.qpos)[mask] / .02).astype(np.int64).tobytes()


class LayoutSampler:
    def __init__(self, env, ctrl, tidy):
        import mujoco
        self.env, self.ctrl, self.tidy = env, ctrl, tidy
        self.m, self.d = env.sim.model, env.sim.data
        self.fk = mujoco.MjData(self.m._model)
        self.native_forward = mujoco.mj_forward
        self.base = ctrl.obj_pos("mobilebase0_base")[:2].copy()
        self.jac = ctrl._base_jac().copy()
        self.robot_gids = {g for g in range(self.m.ngeom)
                           if (self.m.geom_id2name(g) or "").startswith(("robot0_", "gripper0_", "mobilebase0_"))}
        from .furniture_guard import joint_geometry
        _, self.movable_furniture = joint_geometry(env)
        self.fixture_gids = set(range(self.m.ngeom)) - self.robot_gids
        for name in env.objects:
            self.fixture_gids -= {g for g in self.fixture_gids
                                  if (self.m.geom_id2name(g) or "").startswith(name + "_")}
        self.fixture_bounds = [(g, geom_bounds(self.m, self.d, g)) for g in self.fixture_gids
                               if self.m.geom_contype[g] or self.m.geom_conaffinity[g]]
        self.drawers = []
        self.diagnostics = {}
        self._stand_cache = {}
        self.stand_cache_hits = 0
        for fx in env.fixtures.values():
            if type(fx).__name__ == "Drawer" and ctrl.slide_open_frac(fx) > 0.2:
                _, bounds, _ = ctrl._slide_pull_dir(fx)
                if bounds is not None:
                    self.drawers.append(np.asarray(bounds)[:, :2] + np.array([[-0.12, -0.12], [0.12, 0.12]]))

    def stands(self, xy, radii=(.48, .53, .58, .63, .68, .73, .78), n_angles=24):
        """Check oriented robot poses in a separate MjData, including drawer trays."""
        key = (tuple(np.asarray(xy, float)), tuple(radii), n_angles)
        if key in self._stand_cache:
            poses, rejected = self._stand_cache[key]
            self.best_rejected_stand = rejected
            self.stand_cache_hits += 1
            return [p.copy() for p in poses]
        here = self.base
        # Only live collection reuses searches; scene generation stays exactly as screened.
        memo = ((tuple(np.round(np.asarray(xy, float), 4)), tuple(radii), n_angles) + _state_key(self)
                if getattr(self.ctrl, '_planning_memo', False) else None)
        if memo in _FEASIBLE_STANDS:
            poses, self.best_rejected_stand = _FEASIBLE_STANDS[memo]
            poses = [p.copy() for p in poses]
        else:
            poses = self._feasible_stands(xy, radii, n_angles, here)
            if memo is not None:
                if len(_FEASIBLE_STANDS) > 2048:
                    _FEASIBLE_STANDS.clear()
                _FEASIBLE_STANDS[memo] = ([p.copy() for p in poses], self.best_rejected_stand)
        if not poses and n_angles == 24:
            result = self.stands(xy, radii=np.arange(min(radii), max(radii)+.001, .025), n_angles=72)
            self._stand_cache[key] = (result, self.best_rejected_stand)
            return [p.copy() for p in result]
        ordered = sorted(poses, key=lambda p: (round(float(np.linalg.norm(p-xy)), 3),
                                               float(np.linalg.norm(p-here))))
        distinct = []
        for pose in ordered:
            if all(np.linalg.norm(pose - accepted) >= 0.20 for accepted in distinct):
                distinct.append(pose)
        self._stand_cache[key] = (distinct, self.best_rejected_stand)
        return [p.copy() for p in distinct]

    def _feasible_stands(self, xy, radii, n_angles, here):
        initial_R = self.ctrl._base_R()
        initial_yaw = math.atan2(initial_R[1, 0], initial_R[0, 0])
        poses = []
        self.best_rejected_stand = None
        for radius in radii:
            for angle in np.linspace(0, 2 * np.pi, n_angles, endpoint=False):
                stand = xy + radius * np.array([np.cos(angle), np.sin(angle)])
                if any(np.all(stand >= b[0] - 0.26) and np.all(stand <= b[1] + 0.26) for b in self.drawers):
                    continue
                self.fk.qpos[:] = self.d.qpos
                self.fk.qpos[self.ctrl.arm_adr] = self.ctrl.arm_q0
                dq = np.linalg.lstsq(self.jac, stand - here, rcond=None)[0]
                self.fk.qpos[self.ctrl.bf] += dq[0]
                self.fk.qpos[self.ctrl.bs] += dq[1]
                desired_yaw = math.atan2(xy[1] - stand[1], xy[0] - stand[0])
                self.fk.qpos[self.ctrl.byaw] += (desired_yaw - initial_yaw + np.pi) % (2 * np.pi) - np.pi
                self.native_forward(self.m._model, self.fk)
                bid = self.m.body_name2id("mobilebase0_base")
                correction = np.linalg.solve(self.jac, stand-self.fk.xpos[bid, :2])
                self.fk.qpos[self.ctrl.bf] += correction[0]
                self.fk.qpos[self.ctrl.bs] += correction[1]
                self.native_forward(self.m._model, self.fk)
                depth = 0.0
                worst_pair = None
                rejected = False
                from .furniture_guard import planning_contact_rejected
                for c in self.fk.contact[:self.fk.ncon]:
                    if ((c.geom1 in self.robot_gids and c.geom2 in self.fixture_gids) or
                            (c.geom2 in self.robot_gids and c.geom1 in self.fixture_gids)):
                        other = c.geom2 if c.geom1 in self.robot_gids else c.geom1
                        blocked = planning_contact_rejected(c.dist, other in self.movable_furniture,
                                                             fixed_tolerance=.003)
                        if blocked and (not rejected or c.dist < depth):
                            depth = float(c.dist)
                            worst_pair = [self.m.geom_id2name(g) for g in (c.geom1, c.geom2)]
                        rejected |= blocked
                if rejected and (self.best_rejected_stand is None or depth > self.best_rejected_stand["depth"]):
                    self.best_rejected_stand = dict(xy=stand.tolist(), depth=depth, pair=worst_pair)
                if not rejected:
                    bid = self.m.body_name2id("mobilebase0_base")
                    if np.linalg.norm(self.fk.xpos[bid, :2] - stand) < 0.03:
                        poses.append(stand)
        return poses

    def proposals(self, name, occupied, fixture=None, anchor=None, gap=.12,
                  nearby=(), position_valid=None):
        from robocasa.utils.object_utils import point_in_fixture
        original = self.ctrl.obj_pos(name + "_main")
        relocated = fixture is not None
        fixture = fixture if relocated else _source_surface(self.env, self.ctrl, name)
        relative = object_bounds(self.env, name) - original[:2]
        bottom, top = self.ctrl._obj_z_abs(name + "_main")
        support_height = float(np.asarray(fixture.get_ext_sites(all_points=True, relative=False))[:, 2].max())
        reference_height = support_height + original[2] - bottom if relocated else original[2]
        if relocated:
            top = support_height + top - bottom
            bottom = support_height
        bottom = max(bottom, support_height)
        from .placement_geometry import TRAY_HEADROOM
        clearance_top = support_height + TRAY_HEADROOM if name == "c_tray" else top + .12
        obstacles = [b[:, :2] for g, b in self.fixture_bounds
                     if b[1, 2] > bottom + 0.018 and b[0, 2] < clearance_top]
        self.diagnostics[name] = dict(height=[bottom, top], fixture=fixture.name,
            support_points=np.asarray(fixture.get_ext_sites(all_points=True, relative=False)).tolist(),
            relative_footprint=relative.tolist(), occupied=[b.tolist() for b in occupied],
            support_obstacles=[dict(name=self.m.geom_id2name(g), bounds=b.tolist())
                               for g, b in self.fixture_bounds if b[1, 2] > bottom + 0.018
                               and b[0, 2] < top + 0.12
                               and (self.m.geom_id2name(g) or "").startswith(fixture.name + "_")])
        counts = dict(total=0, relation=0, unsupported=0, obstacle=0, drawer=0, no_stand=0)
        self.diagnostics[name]["rejections"] = counts
        from .relation_candidates import near_peer
        centre = original[:2] if anchor is None else np.asarray(anchor)[:2]
        local = []
        for peer in nearby:
            local.extend(near_peer(relative, peer['bounds'], peer['position'], reference_height,
                                   peer['max_distance'], gap, centre))
        local.sort(key=lambda p: (float(np.linalg.norm(p-centre)), tuple(p)))
        self.diagnostics[name]['relation_proposals'] = len(local)
        seen = set()
        for xy in local + surface_candidates(fixture, centre):
            key = tuple(np.round(xy, 10))
            if key in seen:
                continue
            seen.add(key)
            counts["total"] += 1
            if position_valid is not None and not position_valid(np.r_[xy, reference_height]):
                counts['relation'] += 1
                continue
            bounds = relative + xy
            support_box = bounds + np.array([[-0.015, -0.015], [0.015, 0.015]])
            if not all(point_in_fixture([*p, original[2]], fixture, only_2d=True) for p in corners(support_box)):
                counts["unsupported"] += 1
                continue
            if not footprint_clear(bounds, occupied, obstacles, gap=gap):
                counts["obstacle"] += 1
                continue
            if any(not separated(bounds, b, 0.0) for b in self.drawers):
                counts["drawer"] += 1
                continue
            stands = self.stands(xy, radii=(.48, .53, .58, .63, .68, .73, .78)
                                 if name.startswith("c_") else (.48, .53, .58))
            if stands:
                yield xy, bounds, stands, fixture.name
            else:
                counts["no_stand"] += 1
                best = self.best_rejected_stand
                previous = self.diagnostics[name].get("closest_rejected_stand")
                if best and (previous is None or best["depth"] > previous["depth"]):
                    self.diagnostics[name]["closest_rejected_stand"] = best


class AdmissionStop(Exception):
    pass


def clear_initial_turning_space(env, ctrl):
    """Choose a nearby collision-free initial pose before motion is recorded.

    Opening a drawer can leave the base collision-free at its initial yaw but
    unable to turn out. Check its turning envelope, not just its current pose.
    Actual admission previews still check the subsequent continuous motion.
    """
    sampler = LayoutSampler(env, ctrl, [])
    original = sampler.base.copy()
    candidates = [original]
    for radius in (.20, .35, .50, .70, .90):
        candidates += [original + radius * np.array([np.cos(a), np.sin(a)])
                       for a in np.linspace(0, 2*np.pi, 16, endpoint=False)]
    selected = None
    for xy in candidates:
        delta = np.linalg.lstsq(sampler.jac, xy - original, rcond=None)[0]
        valid = True
        for turn in np.linspace(0, 2*np.pi, 16, endpoint=False):
            sampler.fk.qpos[:] = sampler.d.qpos
            sampler.fk.qpos[ctrl.bf] += delta[0]
            sampler.fk.qpos[ctrl.bs] += delta[1]
            sampler.fk.qpos[ctrl.byaw] += turn
            sampler.native_forward(sampler.m._model, sampler.fk)
            for contact in sampler.fk.contact[:sampler.fk.ncon]:
                pair = (int(contact.geom1), int(contact.geom2))
                if ((pair[0] in sampler.robot_gids and pair[1] in sampler.fixture_gids)
                        or (pair[1] in sampler.robot_gids and pair[0] in sampler.fixture_gids)):
                    if contact.dist < -.003:
                        valid = False
                        break
            if not valid:
                break
        if valid:
            selected = (xy, delta)
            break
    if selected is None:
        return dict(ok=False, reason="no_initial_turning_space", original=original.tolist())
    xy, delta = selected
    env.sim.data.qpos[ctrl.bf] += delta[0]
    env.sim.data.qpos[ctrl.bs] += delta[1]
    env.sim.forward()
    return dict(ok=True, original=original.tolist(), xy=xy.tolist(),
                displacement=float(np.linalg.norm(xy-original)))


def verify_approach(ctrl, body, stand, max_steps=2800):
    """Preview approach, pickup and retreat; reject disturbance of other objects."""
    env = ctrl.env
    from .carry_clearance import CarryClearanceError
    from .furniture_guard import FurnitureDisturbance
    from .admitted_pose import signature
    result = dict(ok=False, steps=0, reason=None)
    result['pose_signature'] = signature(ctrl,body)
    with preview_motion(ctrl):
        obj0 = {name: ctrl.obj_pos(name + "_main").copy() for name in env.objects}
        drawer0 = [(fx, ctrl.slide_open_frac(fx)) for fx in env.fixtures.values()
                   if type(fx).__name__ == "Drawer"]
        original_step = env.step
        allow_target_motion = False
        target_name = body.removesuffix("_main")

        def checked_step(action):
            if result["steps"] >= max_steps:
                raise AdmissionStop("motion_budget")
            response = original_step(action)
            result["steps"] += 1
            if result["steps"] % 8 == 0:
                if ctrl.base_body_penetration(skip_inner=False) < -0.008:
                    raise AdmissionStop("base_collision")
                if any(abs(ctrl.slide_open_frac(fx) - fraction) > 0.035 for fx, fraction in drawer0):
                    raise AdmissionStop("drawer_disturbed")
                if any(np.linalg.norm(ctrl.obj_pos(name + "_main") - pos) > 0.025
                       for name, pos in obj0.items() if not (allow_target_motion and name == target_name)):
                    raise AdmissionStop("object_disturbed")
            return response

        env.step = checked_step
        try:
            import os
            if not target_name.startswith("c_") and os.environ.get("PAMM_ASSET_POLICY") != "screen":
                # Start from the original episode state. A prior hover changes
                # OSC posture enough to hide collateral collisions during pick.
                allow_target_motion = True
                ctrl.spawn_stands = dict(getattr(ctrl, "spawn_stands", {}))
                ctrl.spawn_stands[body] = dict(object_xy=obj0[target_name][:2].tolist(),
                                             stand=np.asarray(stand).tolist(),
                                             pose_signature=signature(ctrl, body))
                pick_ok, lift = ctrl.pick(body, retries=3)
                result["pick_preview"] = dict(ok=bool(pick_ok), lift=float(lift))
                if not pick_ok:
                    raise AdmissionStop("pick_not_verified")
                result["held_pick_qpos"] = env.sim.data.qpos.tolist()
                ctrl.retreat_from_fixture()
                result["held_exit_qpos"] = env.sim.data.qpos.tolist()
            else:
                position = ctrl.obj_pos(body)
                ok, _ = ctrl.nav_to_xy(stand, grip=-1.0, facing=position[:2])
                result["stand_error"] = float(np.linalg.norm(ctrl.obj_pos("mobilebase0_base")[:2] - stand))
                if not ok:
                    raise AdmissionStop("navigation_failed")
                position = ctrl.obj_pos(body)
                ctrl.approach_clean(position[:2], max_adv=0.16, min_dist=0.43)
                if getattr(ctrl, "_last_reset_ok", False) is False:
                    raise AdmissionStop("reset_failed")
                ctrl.reach(position + [0.0, 0.0, 0.18], grip=-1.0, max_steps=120, tol=0.025)
                result["hover_error"] = float(np.linalg.norm(ctrl.eef() - (position + [0.0, 0.0, 0.18])))
                if result["hover_error"] > 0.04:
                    raise AdmissionStop("arm_unreachable")
                if not ctrl.reset_arm():
                    raise AdmissionStop("post_hover_reset_failed")
                ctrl.retreat_from_fixture()
            result["ok"] = True
        except (AdmissionStop, CarryClearanceError, FurnitureDisturbance) as ex:
            result["reason"] = str(ex)
        finally:
            from copy import deepcopy
            result['motion_evidence'] = deepcopy(dict(
                pick=getattr(ctrl, 'last_pick_result', None),
                preparation=getattr(ctrl, 'last_navigation_preparation', None),
                clearance=getattr(ctrl, 'last_carry_clearance', None),
                furniture=getattr(ctrl, '_furniture_watch', {}).get('latch')))
            env.step = original_step
    return result



def cached_base_approach(ctrl, body, stand):
    from .admission_cache import verify_base_approach
    return verify_base_approach(ctrl, body, stand,
                                lambda: verify_approach(ctrl, body, stand))


def geometric_admission(ctrl, body, stands):
    """Check collision-free routes to candidate grasp stands."""
    from .navigation_cost import approach_options
    from .pick_approach import usable_grasp_stand
    attempts = []
    position = ctrl.obj_pos(body)
    for stand in stands[:4]:
        stand = np.asarray(stand, float)
        if not usable_grasp_stand(position, stand):
            attempts.append(dict(stand=stand.tolist(), ok=False, reason='grasp_stand_distance'))
            continue
        failures = []
        planner, path = approach_options(ctrl, stand, position[:2], failures=failures)
        attempts.append(dict(stand=stand.tolist(), ok=path is not None,
            reason=None if path is not None else 'no_geometric_base_route',
            path=[np.asarray(p).tolist() for p in path] if path is not None else None,
            rejections=failures))
        if path is not None:
            return dict(ok=True, stand=stand.tolist(), attempts=attempts,
                        physical_grasp_verified=None, admission_profile='interactive')
    return dict(ok=False, reason='no_geometric_pick_route', attempts=attempts,
                physical_grasp_verified=None, admission_profile='interactive')


def clear_pick_lane(xy, stand, bounds, occupied, margin=.04):
    """A pickup and its retraction need a lane as wide as the held object.

    Centre spacing alone allows a short object directly behind a tall neighbour.
    Test the swept footprint from the source to the robot in the tabletop plane.
    """
    relative = np.asarray(bounds)-np.asarray(xy)
    direction = np.asarray(stand)-np.asarray(xy)
    for other in occupied:
        lo = np.asarray(other)[0]-relative[1]-margin
        hi = np.asarray(other)[1]-relative[0]+margin
        enter, leave = 0., 1.
        for axis in range(2):
            if abs(direction[axis]) < 1e-9:
                if not lo[axis] <= xy[axis] <= hi[axis]:
                    enter, leave = 1., 0.
                    break
            else:
                ts = sorted([(lo[axis]-xy[axis])/direction[axis],
                             (hi[axis]-xy[axis])/direction[axis]])
                enter, leave = max(enter, ts[0]), min(leave, ts[1])
        if enter <= leave:
            return False
    return True


def pack_supported(order, proposals, occupied, max_branches=96, validate=None):
    """Bounded backtracking prevents an early centre placement blocking a peer.

    Each candidate already satisfies support and approach geometry. Keep the
    first complete layout, preserving the previous greedy result when it fits.
    """
    remaining = max_branches
    selected = {}
    deepest = [0, order[0] if order else None]

    def visit(index, blocked):
        nonlocal remaining
        if index == len(order):
            return validate is None or validate(selected)
        name = order[index]
        if index >= deepest[0]:
            deepest[:] = [index, name]
        for candidate in proposals(name, blocked):
            if remaining <= 0:
                break
            remaining -= 1
            selected[name] = candidate
            if (validate is None or validate(selected)) and visit(index+1, blocked+[candidate[1]]):
                return True
        selected.pop(name, None)
        return False

    ok = visit(0, list(occupied))
    return selected if ok else None, dict(branches=max_branches-remaining,
                                         failed_object=deepest[1])


def _arrange_reachable_scene(env, ctrl, tidy, required_stage=(), surface_at=None):
    spawn = clear_initial_turning_space(env, ctrl)
    if not spawn["ok"]:
        return False, spawn
    sampler = LayoutSampler(env, ctrl, tidy)
    names = {o["name"] for o in tidy} | {n for n in env.objects if n.startswith("c_")}
    occupied = [object_bounds(env, name) for name in env.objects if name not in names]
    order = sorted(names, key=lambda name: (-np.prod(np.diff(object_bounds(env, name), axis=0)), name))
    from .layout_relations import validate_relations, satisfied
    relations = env._spec.get('initial_relations', [])
    validate_relations(relations, names)
    selected_so_far = {}
    stage_space = dict(required=list(required_stage), checked=0, rejected=0, last={})
    stage_space_cache = {}

    def stage_space_valid(positions, bounds):
        if not required_stage:
            return True
        from .stage_preflight import stage_targets
        from .stage_semantics import are_mates
        from .job_progress import active_progress
        progress = active_progress()
        if progress is not None:
            progress.check_budget()
            progress.work('stage_space_layouts')
        specs = ctrl._semantic_specs
        key = tuple((n, *positions[n], *np.asarray(bounds[n]).ravel())
                    for n in sorted(positions))
        if key in stage_space_cache:
            found = stage_space_cache[key]
            stage_space['last'] = found
            return all(found.get(p) for p in required_stage)
        homes = {n: False for n in specs}
        stage_space['checked'] += 1
        found = {}
        for preference in required_stage:
            found[preference] = None
            for name in sorted(specs):
                mates = [n for n in specs if are_mates(specs, preference, name, n)]
                if not mates:
                    continue
                options = stage_targets(ctrl, specs, preference, name, mates,
                    {n:positions[n] for n in specs}, homes, surface_at,
                    bounds_by_name=bounds, sampler=sampler, limit=1)
                if options:
                    found[preference] = dict(object=name, target=options[0]['target'].tolist(),
                                            gain=options[0]['gain'])
                    break
            if found[preference] is None:
                stage_space['rejected'] += 1
                break
        stage_space['last'] = found
        stage_space_cache[key] = found
        return all(found.get(p) for p in required_stage)

    def relational_proposals(name, blocked):
        nearby = []
        peers = {n: np.r_[p[0], ctrl.obj_pos(n+'_main')[2]]
                 for n,p in selected_so_far.items() if n != name}
        for relation in relations:
            if name in relation['objects'] and relation.get('max_distance') is not None:
                mate = next(n for n in relation['objects'] if n != name)
                if mate in peers:
                    nearby.append(dict(position=peers[mate], bounds=selected_so_far[mate][1],
                                       max_distance=relation['max_distance']))
        anchor = nearby[0]['position'] if nearby else None
        yield from sampler.proposals(name, blocked, anchor=anchor, nearby=nearby,
            position_valid=lambda pos: satisfied(relations, {**peers, name: pos}))
    def lanes_valid(selected):
        nonlocal selected_so_far
        selected_so_far = selected
        positions = {n: np.r_[p[0], ctrl.obj_pos(n+'_main')[2]] for n,p in selected.items()}
        if not satisfied(relations, positions):
            return False
        for name, (xy, bounds, stands, fixture) in selected.items():
            others = occupied + [entry[1] for other, entry in selected.items() if other != name]
            if not any(clear_pick_lane(xy, stand, bounds, others) for stand in stands):
                return False
        if required_stage and len(selected) == len(names):
            bounds = {n:p[1] for n,p in selected.items()}
            return stage_space_valid(positions, bounds)
        return True

    packed, packing = pack_supported(order, relational_proposals, occupied,
                                    max_branches=384 if relations else 96, validate=lanes_valid)
    if packed is None:
        reason = ('no_layout_with_required_stage_space' if stage_space['rejected'] else
                  'no_supported_reachable_slot')
        return False, dict(reason=reason, object=packing["failed_object"],
                           packing=packing, stage_space=stage_space,
                           stand_cache_hits=sampler.stand_cache_hits, diagnostics=sampler.diagnostics)
    plans = {}
    for name, selected in packed.items():
        xy, bounds, stands, fixture = selected
        others = occupied + [entry[1] for other, entry in packed.items() if other != name]
        stands = [stand for stand in stands if clear_pick_lane(xy, stand, bounds, others)]
        original = ctrl.obj_pos(name + "_main").copy()
        plans[name] = dict(original=original.tolist(), xy=xy.tolist(), stands=[s.tolist() for s in stands], fixture=fixture)
        print("  [scene-layout] candidate", name, np.round(xy, 3).tolist(), "stands", len(stands), flush=True)
    for name, plan in plans.items():
        adr = ctrl._obj_qadr(name + "_main")
        env.sim.data.qpos[adr:adr + 2] = plan["xy"]
        bid = env.obj_body_id[name]
        jid = env.sim.model.body_jntadr[bid]
        da = env.sim.model.jnt_dofadr[jid]
        env.sim.data.qvel[da:da + 6] = 0
    env.sim.forward()
    ctrl.spawn_stands = {}
    if getattr(ctrl, '_scene_admission_profile', 'scripted') == 'interactive':
        for name, plan in plans.items():
            check = geometric_admission(ctrl, name + '_main', plan['stands'])
            plan['geometry_check'] = check
            if not check['ok']:
                return False, dict(reason=check['reason'], object=name, objects=plans,
                                   admission_profile='interactive', stage_space=stage_space)
            # No admitted physical pick pose or success cache is fabricated.
            ctrl.spawn_stands[name + '_main'] = dict(object_xy=plan['xy'],
                stand=check['stand'], physical_grasp_verified=None,
                admission_profile='interactive')
        ctrl.scene_admission = dict(mode='reachable', admission_profile='interactive',
            physical_grasp_verified=None, robot_spawn=spawn, packing=packing,
            objects=plans, initial_relations=relations, stage_space=stage_space,
            capacity_rejections=getattr(env, 'capacity_rejections', []),
            stand_cache_hits=sampler.stand_cache_hits)
        return True, ctrl.scene_admission
    rearranged = False
    for name, plan in plans.items():
        plan["attempts"] = []
        for stand in plan["stands"][:3]:
            check = cached_base_approach(ctrl, name + "_main", np.asarray(stand))
            print("  [scene-layout] approach", name, check, flush=True)
            plan["attempts"].append(dict(stand=stand, **check))
            if check["ok"]:
                ctrl.spawn_stands[name + "_main"] = dict(object_xy=plan["xy"], stand=stand,
                    held_pick_qpos=check.get("held_pick_qpos"), held_exit_qpos=check.get("held_exit_qpos"),
                    pose_signature=check.get('pose_signature'))
                break
        if name + "_main" not in ctrl.spawn_stands:
            occupied_now = [object_bounds(env, other) for other in env.objects if other != name]
            original_xy = np.asarray(plan["xy"])
            replacements = 0
            adr = ctrl._obj_qadr(name + "_main")
            peers = {n: ctrl.obj_pos(n+'_main').copy() for n in names if n != name}
            nearby = []
            for relation in relations:
                if name in relation['objects'] and relation.get('max_distance') is not None:
                    mate = next(n for n in relation['objects'] if n != name)
                    nearby.append(dict(position=peers[mate], bounds=object_bounds(env, mate),
                                       max_distance=relation['max_distance']))
            for xy, bounds, stands, fixture in sampler.proposals(name, occupied_now, nearby=nearby,
                    position_valid=lambda pos: satisfied(relations, {**peers, name: pos})):
                # Skip identical poses while preserving nearby candidates in narrow placement bands.
                if np.linalg.norm(xy - original_xy) < 1e-6:
                    continue
                positions = {n: ctrl.obj_pos(n+'_main').copy() for n in names}
                positions[name][:2] = xy
                footprints = {n: object_bounds(env, n) for n in names}
                footprints[name] = bounds
                if not stage_space_valid(positions, footprints):
                    plan.setdefault('resample_stage_rejections', []).append(
                        dict(xy=xy.tolist(), required=stage_space['last']))
                    continue
                replacements += 1
                env.sim.data.qpos[adr:adr + 2] = xy
                env.sim.forward()
                stands = [stand for stand in stands if clear_pick_lane(xy, stand, bounds, occupied_now)]
                for stand in stands[:2]:
                    check = cached_base_approach(ctrl, name + "_main", stand)
                    plan["attempts"].append(dict(xy=xy.tolist(), stand=stand.tolist(), **check))
                    print("  [scene-layout] resample", name, np.round(xy, 3).tolist(), check, flush=True)
                    if check["ok"]:
                        plan["xy"] = xy.tolist()
                        ctrl.spawn_stands[name + "_main"] = dict(object_xy=xy.tolist(), stand=stand.tolist(),
                            held_pick_qpos=check.get("held_pick_qpos"), held_exit_qpos=check.get("held_exit_qpos"),
                            pose_signature=check.get('pose_signature'))
                        rearranged = True
                        break
                if name + "_main" in ctrl.spawn_stands:
                    break
                env.sim.data.qpos[adr:adr + 2] = original_xy
                env.sim.forward()
                if replacements >= 6:
                    break
            if name + "_main" not in ctrl.spawn_stands:
                return False, dict(reason="approach_not_verified", object=name, objects=plans,
                                   stage_space=stage_space)
    if rearranged:
        for name, plan in plans.items():
            stand = ctrl.spawn_stands[name + "_main"]["stand"]
            check = cached_base_approach(ctrl, name + "_main", np.asarray(stand))
            plan["final_layout_check"] = check
            if not check["ok"]:
                return False, dict(reason="final_layout_approach_failed", object=name, objects=plans,
                                   stage_space=stage_space)
            ctrl.spawn_stands[name + "_main"].update(held_pick_qpos=check.get("held_pick_qpos"),
                held_exit_qpos=check.get("held_exit_qpos"), pose_signature=check.get('pose_signature'))
    if not satisfied(relations, {n: ctrl.obj_pos(n+'_main') for n in names}):
        return False, dict(reason='initial_relations_lost_during_physical_admission', relations=relations)
    if not stage_space_valid({n: ctrl.obj_pos(n+'_main').copy() for n in names},
                             {n: object_bounds(env, n) for n in names}):
        return False, dict(reason='required_stage_space_lost_during_physical_admission',
                           object=name, objects=plans, stage_space=stage_space)
    ctrl.scene_admission = dict(mode="reachable", robot_spawn=spawn, packing=packing, objects=plans,
                                initial_relations=relations,
                                stage_space=stage_space,
                                capacity_rejections=getattr(env, "capacity_rejections", []),
                                stand_cache_hits=sampler.stand_cache_hits)
    print("  [scene-layout] verified", {n: p["xy"] for n, p in plans.items()}, flush=True)
    return True, ctrl.scene_admission


def arrange_reachable_scene(env, ctrl, tidy, required_stage=(), surface_at=None):
    """Search for reachable initial placements and validate each candidate before recording."""
    if any(p not in ('F', 'C') for p in required_stage) or (required_stage and surface_at is None):
        raise ValueError('Stage-space requirements need F/C preferences and a support lookup')
    initial_qpos = env.sim.data.qpos.copy()
    initial_qvel = env.sim.data.qvel.copy()
    original_fixtures = {}
    for cfg in env.object_cfgs:
        fixture = cfg["placement"]["fixture"]
        original_fixtures[cfg["name"]] = env.fixtures[fixture] if isinstance(fixture, str) else fixture
    original_zones = list(env._zone_surfaces)
    from .source_surface_assignment import forbidden_sources
    home_surfaces = getattr(env, 'source_surface_assignment', {}).get('home_surfaces', {})
    specs_by_name = {o['name']: o for o in tidy}

    def source_allowed(names, surface_name):
        forbidden = forbidden_sources([specs_by_name[name] for name in names], home_surfaces,
                                      [s[0] for s in original_zones])
        return surface_name not in forbidden

    ok, report = _arrange_reachable_scene(env, ctrl, tidy, required_stage, surface_at)
    if ok:
        return ok, report
    failed = report.get("object")
    spec = next((o for o in tidy if o["name"] == failed), None)
    if spec is None:
        return ok, report
    zone = int(spec.get("zone", 0)) % len(original_zones)
    # A source's abstract zone may also identify another object's home. That
    # fixes the HOME binding, not these source objects on an unreachable slab.
    bound_home_zones = {int(o.get('home_zone', o.get('zone', 0))) % len(original_zones)
                        for o in tidy}
    source = original_fixtures[failed]
    names = {o["name"] for o in tidy if int(o.get("zone", 0)) % len(original_zones) == zone}
    used = {original_fixtures[o['name']].name for o in tidy if o['name'] not in names}

    def area(surface):
        pts = np.asarray(surface[1].get_ext_sites(all_points=True, relative=False))
        return float(np.prod(pts[:, :2].max(0)-pts[:, :2].min(0)))

    candidates = [s for s in env._surfaces if s[0] not in used and s[1] is not source
                  and source_allowed(names, s[0])]
    candidates.sort(key=area, reverse=True)
    attempts = []
    for replacement in candidates[:4]:
        env.sim.data.qpos[:] = initial_qpos
        env.sim.data.qvel[:] = initial_qvel
        env._zone_surfaces = list(original_zones)
        if zone not in bound_home_zones:
            env._zone_surfaces[zone] = replacement
        for cfg in env.object_cfgs:
            cfg["placement"]["fixture"] = original_fixtures[cfg["name"]]
        source_pts = np.asarray(source.get_ext_sites(all_points=True, relative=False))
        new_pts = np.asarray(replacement[1].get_ext_sites(all_points=True, relative=False))
        centre = (new_pts[:, :2].min(0)+new_pts[:, :2].max(0))/2
        dz = float(new_pts[:, 2].max()-source_pts[:, 2].max())
        for name in names:
            cfg = next(c for c in env.object_cfgs if c["name"] == name)
            cfg["placement"]["fixture"] = replacement[1]
            adr = ctrl._obj_qadr(name + "_main")
            env.sim.data.qpos[adr:adr+2] = centre
            env.sim.data.qpos[adr+2] += dz
        env.sim.forward()
        print("  [scene-layout] retry source zone", zone, source.name, "->", replacement[0], flush=True)
        passed, candidate_report = _arrange_reachable_scene(env, ctrl, tidy, required_stage, surface_at)
        attempts.append(dict(fixture=replacement[0], ok=passed,
                             reason=candidate_report.get("reason"), object=candidate_report.get("object"),
                             evidence=candidate_report if not passed else None))
        if passed:
            candidate_report["zone_rebindings"] = [dict(zone=zone, original=source.name,
                fixture=replacement[0], objects=sorted(names), attempts=attempts,
                home_zone_binding_preserved=zone in bound_home_zones)]
            return True, candidate_report
    report["zone_rebinding_attempts"] = attempts
    if required_stage and len(attempts) < 4 and zone not in bound_home_zones:
        from .preference_components import connected
        from .preference_tables import affinity
        specs = ctrl._semantic_specs
        close = [tuple(r['objects']) for r in env._spec.get('initial_relations', [])
                 if r.get('max_distance') is not None and set(r['objects']) <= set(specs)]
        blocks = connected(sorted(specs), close)
        missing_stage_space = report.get('reason') in (
            'no_layout_with_required_stage_space',
            'required_stage_space_lost_during_physical_admission')
        blocks.sort(key=lambda block: (
            0 if missing_stage_space or failed in block else 1,
            sum(affinity(specs[n]['asset'], specs[p]['asset']) for n in block for p in specs if p != n),
            len(block), tuple(sorted(block))))
        rebindings = []
        surfaces = sorted(env._surfaces, key=lambda s: (-area(s), s[0]))
        for block in blocks:
            for replacement in surfaces:
                if not source_allowed(block, replacement[0]):
                    continue
                if all(original_fixtures[n] is replacement[1] for n in block):
                    continue
                rebindings.append((block, replacement))
        for block, replacement in rebindings[:4-len(attempts)]:
            env.sim.data.qpos[:] = initial_qpos
            env.sim.data.qvel[:] = initial_qvel
            env._zone_surfaces = list(original_zones)
            for cfg in env.object_cfgs:
                cfg['placement']['fixture'] = original_fixtures[cfg['name']]
            new_pts = np.asarray(replacement[1].get_ext_sites(all_points=True, relative=False))
            centre = (new_pts[:, :2].min(0)+new_pts[:, :2].max(0))/2
            changed = []
            for name in sorted(block):
                src = original_fixtures[name]
                src_pts = np.asarray(src.get_ext_sites(all_points=True, relative=False))
                adr = ctrl._obj_qadr(name+'_main')
                env.sim.data.qpos[adr:adr+2] = centre
                env.sim.data.qpos[adr+2] += float(new_pts[:,2].max()-src_pts[:,2].max())
                next(c for c in env.object_cfgs if c['name']==name)['placement']['fixture'] = replacement[1]
                changed.append(dict(object=name, original=src.name, fixture=replacement[0]))
            env.sim.forward()
            print('  [scene-layout] retry source objects', changed, flush=True)
            passed, evidence = _arrange_reachable_scene(env, ctrl, tidy, required_stage, surface_at)
            attempt = dict(mode='object_source_rebinding', objects=changed, ok=passed,
                           reason=evidence.get('reason'), evidence=evidence if not passed else None)
            attempts.append(attempt)
            if passed:
                evidence['source_rebindings'] = changed
                evidence['source_rebinding_attempts'] = attempts
                return True, evidence
        report['source_rebinding_attempts'] = attempts
    return False, report
