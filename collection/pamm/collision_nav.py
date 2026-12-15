"""Translation paths from live collision geometry, with exact endpoint checks.

The mobile base has independent forward/side controls. Keeping its yaw fixed
avoids sweeping the carried object and arm through furniture at every waypoint.
"""
from __future__ import annotations

import heapq
import math
import numpy as np

ROUTE_MARGIN = .055
APPROACH_TURN_TOL = .005


def astar(grid, start, goal, penalty=None):
    """Eight-connected search; diagonal edges may not cut occupied corners."""
    h, w = grid.shape
    if penalty is not None and (penalty.shape != grid.shape or
                               not np.isfinite(penalty).all() or np.any(penalty < 0)):
        raise ValueError("Route penalties must be finite nonnegative costs on the same grid")
    distance, previous = {start: 0.0}, {}
    queue = [(math.dist(start, goal), 0.0, start)]
    while queue:
        _, cost, current = heapq.heappop(queue)
        if cost > distance[current]:
            continue
        if current == goal:
            path = [current]
            while path[-1] != start:
                path.append(previous[path[-1]])
            return path[::-1]
        x, y = current
        for dx, dy in ((1,0), (-1,0), (0,1), (0,-1), (1,1), (1,-1), (-1,1), (-1,-1)):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < w and 0 <= ny < h) or grid[ny, nx]:
                continue
            if dx and dy and (grid[y, nx] or grid[ny, x]):
                continue
            extra = 0. if penalty is None else (penalty[y, x]+penalty[ny, nx])/2
            nxt, nc = (nx, ny), cost + math.hypot(dx, dy)*(1+extra)
            if nc < distance.get(nxt, math.inf):
                distance[nxt], previous[nxt] = nc, current
                heapq.heappush(queue, (nc + math.dist(nxt, goal), nc, nxt))
    return None


class TranslationPlanner:
    def __init__(self, ctrl, goal, resolution=.08, margin=ROUTE_MARGIN, yaw_offset=0., at_xy=None,
                 qpos_override=None, held_body=None, soft_clashes=False):
        import mujoco
        from .scene_placement import geom_bounds
        self.ctrl = ctrl
        from .furniture_guard import joint_geometry
        _, self.movable_furniture = joint_geometry(ctrl.env)
        self.model, self.data = ctrl.env.sim.model, ctrl.env.sim.data
        m, d = self.model, self.data
        actual_base = ctrl.obj_pos("mobilebase0_base")[:2].copy()
        self.base = actual_base if at_xy is None else np.asarray(at_xy, float)
        self.goal = np.asarray(goal, float)
        self.fk = mujoco.MjData(m._model)
        self.forward = mujoco.mj_forward
        if qpos_override is not None:
            self.fk.qpos[:] = qpos_override
            self.forward(m._model, self.fk)
            actual_base = self.fk.xpos[m.body_name2id("mobilebase0_base"), :2].copy()
            self.base = actual_base if at_xy is None else np.asarray(at_xy, float)
        self.jac = ctrl._base_jac()
        self.qpos = np.asarray(d.qpos if qpos_override is None else qpos_override).copy()
        self.held_body = held_body or getattr(ctrl, "_sticky_body", None)
        self.qpos[ctrl.byaw] += yaw_offset
        held_body = self.held_body
        if held_body and (abs(yaw_offset) > 1e-9 or at_xy is not None):
            adr = ctrl._obj_qadr(held_body)
            c, sn = math.cos(yaw_offset), math.sin(yaw_offset)
            rotation = np.array([[c, -sn], [sn, c]])
            self.qpos[adr:adr+2] = self.base + rotation @ (self.qpos[adr:adr+2] - actual_base)
            quat = np.array([math.cos(yaw_offset/2), 0., 0., math.sin(yaw_offset/2)])
            out = np.zeros(4)
            mujoco.mju_mulQuat(out, quat, self.qpos[adr+3:adr+7])
            self.qpos[adr+3:adr+7] = out
        self.fk.qpos[:] = self.qpos
        self.forward(m._model, self.fk)
        if abs(yaw_offset) > 1e-9 or at_xy is not None:
            bid = m.body_name2id("mobilebase0_base")
            correction = np.linalg.solve(self.jac, self.base-self.fk.xpos[bid, :2])
            self.qpos[ctrl.bf] += correction[0]
            self.qpos[ctrl.bs] += correction[1]
            self.fk.qpos[:] = self.qpos
            self.forward(m._model, self.fk)
        self.robot = {g for g in range(m.ngeom) if (m.geom_id2name(g) or "").startswith(
            ("mobilebase0_", "robot0_", "gripper0_"))}
        held = self.held_body
        if held:
            prefix = held.removesuffix("_main") + "_"
            self.robot |= {g for g in range(m.ngeom) if (m.geom_id2name(g) or "").startswith(prefix)}
        self.obstacles = set(range(m.ngeom)) - self.robot
        robot_bounds, obstacle_bounds = [], []
        for gid in range(m.ngeom):
            if not (m.geom_contype[gid] or m.geom_conaffinity[gid]):
                continue
            box = geom_bounds(m, self.fk, gid)
            if gid in self.robot:
                robot_bounds.append(box)
            elif box[1, 2] > .08:  # Floor contacts support the base.
                obstacle_bounds.append(box)
        self.boxes = []
        for rb in robot_bounds:
            for ob in obstacle_bounds:
                if ob[0, 2] < rb[1, 2] - .003 and ob[1, 2] > rb[0, 2] + .003:
                    self.boxes.append(np.array([ob[0, :2] - rb[1, :2] + self.base - margin,
                                                ob[1, :2] - rb[0, :2] + self.base + margin]))
        self.boxes = np.asarray(self.boxes).reshape(-1, 2, 2)
        # Restrict to the kitchen and a modest routing margin.
        points = [self.base, self.goal] + [np.asarray(fx.pos)[:2] for fx in ctrl.env.fixtures.values()]
        self.lo = np.min(points, axis=0) - 1.
        hi = np.max(points, axis=0) + 1.
        self.res = resolution
        nx, ny = np.ceil((hi - self.lo) / resolution).astype(int)
        self.grid = np.zeros((ny, nx), bool)
        for box in self.boxes:
            low = np.ceil((box[0] - self.lo) / resolution - .5).astype(int)
            high = np.floor((box[1] - self.lo) / resolution - .5).astype(int)
            self.grid[max(0, low[1]):max(0, min(ny, high[1]+1)),
                      max(0, low[0]):max(0, min(nx, high[0]+1))] = True
        self.penalty = None
        planner = getattr(ctrl, "_live_planner", None)
        held_name = self.held_body.removesuffix("_main") if self.held_body else None
        if soft_clashes and planner is not None and planner.target == "S" and held_name in planner.specs:
            from .preference_tables import clash
            from .preference_components import DELTA
            offset = self.fk.xpos[m.body_name2id(self.held_body), :2]-self.base
            ys, xs = np.indices(self.grid.shape)
            centres = self.lo + (np.stack((xs, ys), axis=-1)+.5)*self.res + offset
            penalty = np.zeros_like(self.grid, dtype=float)
            for name, spec in planner.specs.items():
                if name == held_name or not clash(planner.specs[held_name]["asset"], spec["asset"]) or planner.home(name):
                    continue
                distance = np.linalg.norm(centres-ctrl.obj_pos(name+"_main")[:2], axis=-1)
                penalty += np.maximum(0., 1.-distance/DELTA)
            if np.any(penalty):
                self.penalty = penalty

    def point(self, cell):
        return self.lo + (np.asarray(cell) + .5) * self.res

    def exact_clear(self, xy):
        self.fk.qpos[:] = self.qpos
        delta = np.linalg.solve(self.jac, np.asarray(xy) - self.base)
        self.fk.qpos[self.ctrl.bf] += delta[0]
        self.fk.qpos[self.ctrl.bs] += delta[1]
        held = self.held_body
        if held:
            adr = self.ctrl._obj_qadr(held)
            if adr is not None:
                self.fk.qpos[adr:adr+2] += np.asarray(xy) - self.base
        self.forward(self.model._model, self.fk)
        return self.contacts_clear()

    def turn_clear(self, turn):
        import mujoco
        for angle in np.linspace(0., turn, max(2, int(abs(turn)/.10)+1)):
            self.fk.qpos[:] = self.qpos
            self.fk.qpos[self.ctrl.byaw] += angle
            held = self.held_body
            if held:
                adr = self.ctrl._obj_qadr(held)
                c, sn = math.cos(angle), math.sin(angle)
                rotation = np.array([[c, -sn], [sn, c]])
                self.fk.qpos[adr:adr+2] = self.base + rotation @ (self.qpos[adr:adr+2]-self.base)
                quat = np.array([math.cos(angle/2), 0., 0., math.sin(angle/2)])
                out = np.zeros(4)
                mujoco.mju_mulQuat(out, quat, self.qpos[adr+3:adr+7])
                self.fk.qpos[adr+3:adr+7] = out
            self.forward(self.model._model, self.fk)
            if held:
                bid = self.model.body_name2id("mobilebase0_base")
                self.fk.qpos[adr:adr+2] += self.fk.xpos[bid, :2] - self.base
                self.forward(self.model._model, self.fk)
            if not self.contacts_clear():
                return False
        rotated = self.fk.qpos.copy()
        bid = self.model.body_name2id("mobilebase0_base")
        correction = np.linalg.solve(self.jac, self.base-self.fk.xpos[bid, :2])
        for fraction in np.linspace(0., 1., 14):
            self.fk.qpos[:] = rotated
            self.fk.qpos[self.ctrl.bf] += fraction*correction[0]
            self.fk.qpos[self.ctrl.bs] += fraction*correction[1]
            if held:
                adr = self.ctrl._obj_qadr(held)
                self.fk.qpos[adr:adr+2] += self.jac @ (fraction*correction)
            self.forward(self.model._model, self.fk)
            if not self.contacts_clear():
                return False
        return True

    def contacts_clear(self):
        from .furniture_guard import planning_contact_rejected
        for c in self.fk.contact[:self.fk.ncon]:
            if (c.geom1 in self.robot) != (c.geom2 in self.robot):
                other = c.geom2 if c.geom1 in self.robot else c.geom1
                rejected = planning_contact_rejected(c.dist, other in self.movable_furniture)
                name = self.model.geom_id2name(other) or ""
                if rejected and "floor" not in name:
                    self.last_collision = dict(pair=[self.model.geom_id2name(int(c.geom1)),
                                                      self.model.geom_id2name(int(c.geom2))],
                                               penetration=float(-c.dist))
                    return False
        return True

    def segment(self, start, end, exact=False):
        n = max(1, int(np.ceil(np.linalg.norm(end-start) / .035)))
        for point in np.linspace(start, end, n+1):
            if exact:
                if not self.exact_clear(point):
                    return False
            elif np.any(np.all(point >= self.boxes[:,0], axis=1) & np.all(point <= self.boxes[:,1], axis=1)):
                return False
        return True

    def connect(self, point):
        ys, xs = np.nonzero(~self.grid)
        cells = np.column_stack((xs, ys))
        distance = np.linalg.norm(self.lo + (cells+.5)*self.res - point, axis=1)
        for i in np.argsort(distance)[:80]:
            if distance[i] > .85:
                break
            cell = tuple(cells[i])
            if self.segment(point, self.point(cell), exact=True):
                return cell
        return None

    def plan(self):
        self.last_plan_failure = None
        if self.penalty is None and self.segment(self.base, self.goal):
            return [self.goal]
        start, goal = self.connect(self.base), self.connect(self.goal)
        if start is None or goal is None:
            self.last_plan_failure = dict(reason='endpoint_disconnected',
                                          start_connected=start is not None,
                                          goal_connected=goal is not None)
            return None
        cells = astar(self.grid, start, goal, self.penalty)
        if cells is None:
            self.last_plan_failure = dict(reason='grid_disconnected')
            return None
        points = [self.point(c) for c in cells]
        if self.penalty is not None:
            # Preserve the cost-aware path through the grid.
            return points + [self.goal]
        result, i = [points[0]], 0
        while i < len(points)-1:
            end = i+1
            for j in range(i+2, len(points)):
                if not self.segment(points[i], points[j]):
                    break
                end = j
            result.append(points[end])
            i = end
        result.append(self.goal)
        return result


def clearance_limit(ctrl, direction, distance, stopping_margin):
    """Bound a straight command and its braking margin using copied geometry."""
    start = ctrl.obj_pos('mobilebase0_base')[:2].copy()
    direction = np.asarray(direction, float)
    planner = TranslationPlanner(ctrl, start)
    if not planner.exact_clear(start):
        return 0.
    for fraction in (1., .75, .5, .25):
        candidate = float(distance)*fraction
        goal = start + direction*(candidate+stopping_margin)
        if planner.segment(start, goal, exact=True):
            return candidate
    return 0.


def retreat_limit(ctrl, distance, stopping_margin=.01):
    """Compute reverse clearance with a stopping margin."""
    return clearance_limit(ctrl, -np.asarray(ctrl._base_R(), float)[:2, 0], distance, stopping_margin)


def forward_limit(ctrl, distance, stopping_margin=.03):
    """Bound creep before contact."""
    return clearance_limit(ctrl, np.asarray(ctrl._base_R(), float)[:2, 0], distance, stopping_margin)


def _record_rejection(ctrl, stage, planner, **detail):
    from copy import deepcopy
    row = dict(stage=stage, start=planner.base.tolist(), goal=planner.goal.tolist(),
               held_body=planner.held_body,
               collision=deepcopy(getattr(planner, 'last_collision', None)),
               plan_failure=deepcopy(getattr(planner, 'last_plan_failure', None)), **detail)
    ctrl.last_navigation_rejections = list(getattr(ctrl, 'last_navigation_rejections', [])) + [row]


def _translate(ctrl, goal, grip, allow_turn=True):
    if grip <= .5:
        _, offset, _ = ctrl.grip_ori_report()
        if offset < 0 or offset > 15:
            from .navigation_prepare import reset_for_navigation
            if not reset_for_navigation(ctrl):
                return False, 0.
    planner = TranslationPlanner(ctrl, goal, soft_clashes=True)
    path = planner.plan()
    if path is None and allow_turn:
        _record_rejection(ctrl, 'translation_initial', planner)
        # A narrow approach may fit at another yaw. Validate the entire turn
        # before commanding it, then replan from the actual resulting pose.
        yaw = math.atan2(ctrl._base_R()[1, 0], ctrl._base_R()[0, 0])
        bearing = math.atan2(goal[1]-planner.base[1], goal[0]-planner.base[0])
        turns = [(bearing-yaw+math.pi) % (2*math.pi)-math.pi,
                 math.pi/2, -math.pi/2, math.pi]
        for turn in turns:
            if abs(turn) < .08:
                continue
            if not planner.turn_clear(turn):
                _record_rejection(ctrl, 'translation_turn', planner, turn=float(turn))
                continue
            alternative = TranslationPlanner(ctrl, goal, yaw_offset=turn, soft_clashes=True)
            if alternative.plan() is None:
                _record_rejection(ctrl, 'translation_after_predicted_turn', alternative, turn=float(turn))
                continue
            target = planner.base + np.array([math.cos(yaw+turn), math.sin(yaw+turn)])
            ctrl.face_target(target, grip=grip)
            planner = TranslationPlanner(ctrl, goal, soft_clashes=True)
            path = planner.plan()
            if path is None:
                _record_rejection(ctrl, 'translation_after_actual_turn', planner, turn=float(turn))
            if path is not None:
                print("    [collision-nav] validated turn %.0f deg" % math.degrees(turn), flush=True)
                break
        if path is None:
            print("    [collision-nav] no collision-free translation path", flush=True)
            return False, 0.
    if path is None:
        _record_rejection(ctrl, 'translation_fixed_yaw', planner)
        return False, 0.
    total = 0.
    print("    [collision-nav] %d waypoints, fixed yaw" % len(path), flush=True)
    for point in path:
        live = TranslationPlanner(ctrl, point)
        if not live.segment(live.base, np.asarray(point), exact=True):
            _record_rejection(ctrl, 'waypoint_revalidation', live)
            return False, total
        ok, travel = ctrl.drive_base_to(point, grip=grip, face=False, tol=.025)
        total += travel
        if not ok:
            _record_rejection(ctrl, 'waypoint_tracking', live,
                actual=ctrl.obj_pos('mobilebase0_base')[:2].tolist())
            return False, total
    return np.linalg.norm(ctrl.obj_pos("mobilebase0_base")[:2] - goal) < .10, total


def free_turn_points(origin, goal, limit=16):
    """Rank free turning points by the added travel distance."""
    ys, xs = np.nonzero(~origin.grid)
    points = origin.lo + (np.column_stack((xs, ys)) + .5) * origin.res
    distance = (np.linalg.norm(points-origin.base, axis=1) +
                np.linalg.norm(points-np.asarray(goal), axis=1))
    selected = []
    for index in np.argsort(distance, kind='stable'):
        point = points[index]
        if any(np.linalg.norm(point-other) < .5 for other in selected):
            continue
        selected.append(point)
        yield point
        if len(selected) >= limit:
            return


def facing_candidates(ctrl, goal, facing, qpos_override=None, held_body=None, failures=None):
    """Shared read-only approach geometry for route estimates and execution."""
    goal, facing = np.asarray(goal, float), np.asarray(facing, float)
    direction = facing-goal
    length = float(np.linalg.norm(direction))
    if length < .05:
        return
    direction /= length
    origin = TranslationPlanner(ctrl, goal, qpos_override=qpos_override, held_body=held_body)
    current = origin.base.copy()
    bid = origin.model.body_name2id('mobilebase0_base')
    rotation = origin.fk.xmat[bid].reshape(3, 3)
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    desired = math.atan2(direction[1], direction[0])
    turn = (desired-yaw+math.pi) % (2*math.pi)-math.pi
    # Every preparation reaches the same final pose. A blocked endpoint cannot
    # be repaired by searching another place to turn (23 repeated failures in
    # the recorded spray layout); keep its collision evidence and stop here.
    endpoint = TranslationPlanner(ctrl, goal, yaw_offset=turn, at_xy=goal,
                                  qpos_override=qpos_override, held_body=held_body)
    if not endpoint.exact_clear(goal):
        if failures is not None:
            failures.append(dict(stage='target_pose', goal=goal.tolist(), turn=float(turn),
                                 collision=getattr(endpoint, 'last_collision', None)))
        return
    side = np.array([-direction[1], direction[0]])
    points = [current]+[goal-back*direction+lateral*side
                       for back in (.40, .65) for lateral in (0., .35, -.35)]
    found = False

    def preparations():
        for point in points:
            yield point, 'local'
        if not found:
            for point in free_turn_points(origin, goal):
                yield point, 'free_grid'

    def reject(stage, planner, prep):
        if failures is not None:
            failures.append(dict(stage=stage, preparation=prep.tolist(), goal=goal.tolist(),
                                 turn=float(turn), collision=getattr(planner, 'last_collision', None),
                                 plan_failure=getattr(planner, 'last_plan_failure', None)))

    for prep, source in preparations():
        prefix = []
        if np.linalg.norm(prep-current) > .03:
            approach = TranslationPlanner(ctrl, prep, qpos_override=qpos_override, held_body=held_body)
            prefix = approach.plan()
            if prefix is None:
                reject('preparation_route', approach, prep)
                continue
        local = TranslationPlanner(ctrl, goal, at_xy=prep, qpos_override=qpos_override, held_body=held_body)
        if abs(turn) > .08 and not local.turn_clear(turn):
            reject('turn', local, prep)
            continue
        aligned = TranslationPlanner(ctrl, goal, yaw_offset=turn, at_xy=prep,
                                     qpos_override=qpos_override, held_body=held_body)
        route = aligned.plan()
        if route is None:
            reject('final_approach', aligned, prep)
            continue
        found = True
        yield dict(preparation=prep, preparation_source=source, direction=direction, desired=desired,
                   planner=aligned, path=list(prefix)+list(route))


def _navigate_impl(ctrl, goal, grip, facing=None, _reset_retry=False):
    """Orient in free space before entering a manipulation stand.

    The yaw joint is offset from the reported base centre. Turning beside a
    counter can sweep the base through a drawer even when both final poses fit.
    Check that whole turn, and use a preparation point if it does not fit here.
    """
    goal = np.asarray(goal, float)
    # Evaluate candidates with the arm in its travel pose.
    if grip <= .5:
        _, offset, _ = ctrl.grip_ori_report()
        if offset < 0 or offset > 15:
            from .navigation_prepare import reset_for_navigation
            if not reset_for_navigation(ctrl):
                return False, 0.
    if facing is None:
        return _translate(ctrl, goal, grip)
    direction = np.asarray(facing, float)-goal
    length = np.linalg.norm(direction)
    if length < .05:
        return _translate(ctrl, goal, grip)
    current = ctrl.obj_pos("mobilebase0_base")[:2].copy()
    failures = []
    for candidate in facing_candidates(ctrl, goal, facing, failures=failures):
        prep, direction, desired = candidate['preparation'], candidate['direction'], candidate['desired']
        ctrl.last_navigation_rejections = failures
        total = 0.
        if np.linalg.norm(prep-current) > .03:
            ok, travel = _translate(ctrl, prep, grip, allow_turn=False)
            total += travel
            if not ok:
                return False, total
        actual = TranslationPlanner(ctrl, goal)
        yaw = math.atan2(ctrl._base_R()[1, 0], ctrl._base_R()[0, 0])
        turn = (desired-yaw+math.pi) % (2*math.pi)-math.pi
        if abs(turn) > .08:
            if not actual.turn_clear(turn):
                _record_rejection(ctrl, 'actual_turn_revalidation', actual, turn=float(turn))
                return False, total
            # A distant target gives the desired yaw without eccentric motion
            # changing the bearing appreciably during the turn.
            # A 1.55-degree residual invalidated the predicted sink endpoint
            # beside a cabinet handle. Keep the collision threshold and converge
            # more closely before replanning with the actual arm/base pose.
            ctrl.face_target(actual.base + 10.*direction, grip=grip, tol=APPROACH_TURN_TOL)
        ok, travel = _translate(ctrl, goal, grip, allow_turn=False)
        print("    [collision-nav] approach with target yaw", flush=True)
        return ok, total+travel
    # Preserve already feasible approaches; only retry a rejected empty-hand
    # approach after the actual arm reset changes its collision geometry.
    if (not _reset_retry and grip <= .5
            and getattr(ctrl, "_sticky_body", None) is None):
        print("    [collision-nav] empty-hand approach rejected; reset then replan once", flush=True)
        from .navigation_prepare import reset_for_navigation
        if reset_for_navigation(ctrl):
            return _navigate_impl(ctrl, goal, grip, facing=facing, _reset_retry=True)
    print("    [collision-nav] no safe turning approach to manipulation stand", flush=True)
    ctrl.last_navigation_rejections = failures
    return False, 0.


def navigate(ctrl, goal, grip, facing=None):
    """Track a navigation task across retries."""
    from .navigation_evidence import navigation_task
    from .admitted_pose import valid_entry
    if facing is None:
        for body, entry in getattr(ctrl, "spawn_stands", {}).items():
            if (np.linalg.norm(np.asarray(goal)-np.asarray(entry["stand"])) < .04
                    and valid_entry(ctrl, body, entry)):
                facing = ctrl.obj_pos(body)[:2].copy()
                break
    # Both the reference and the controller receive this same resolved target.
    with navigation_task(ctrl, goal, facing) as evidence:
        ctrl.last_navigation_rejections = []
        result = _navigate_impl(ctrl, goal, grip, facing=facing)
        evidence['arrived'] = bool(result[0])
        return result
