"""Stepwise navigation, grasp and placement assists."""
from __future__ import annotations
import math
import numpy as np

SCHEMA = 'mm-assist/1'
KINDS = ('nav', 'grasp', 'place', 'tuck', 'move')
ARM_FAST, ARM_SLOW = .0175, .006      # m of goal travel per control step
ARM_CARRY, ARM_RAMP = .007, .002      # holding an object: slower arm, ramped increments
BASE_MAX, YAW_MAX = .5, .5            # same magnitudes as a held key (coarse)
# Driving limits use keyboard action units. Fine and coarse key magnitudes are 0.125 and 0.5.
FREE_SPEED, CARRY_SPEED = .35, .2     # translation limit, empty / holding
CARRY_HAND, CARRY_CLEARANCE = .20, .08  # travel pose over the highest surface: hand, held object's bottom
FREE_YAW, CARRY_YAW = .35, .2         # yaw-rate limit, empty / holding
BASE_ACCEL, YAW_ACCEL = .012, .012    # max increase of the command per control step
BASE_DECEL, YAW_DECEL = .025, .025    # braking may be faster than speeding up
LONG_LEG = 1.5                        # m: shorter routes keep their heading until the final approach
FINAL_WINDOW = 2.0                    # m before the stand: look for a clear place to turn to the stand heading
TURN_IN_PLACE = .5                    # rad: larger heading errors stop translation first
SITE = 'gripper0_right_grip_site'
FINGER_DEPTH = .045                   # m the pads can reach below an object's top
MAX_REACH = .74                       # m base centre -> hand target; operators stay within 0.70
# Minimum overhead clearance for a top-down grasp and lift.
HEADROOM_MIN = .25
CLOSE_IN_MARGIN = .08                 # m inside MAX_REACH that a grasp/put-down closes in to
WRIST_JOINT = 'robot0_joint7'         # last arm joint: turns the fingers about the vertical
WRIST_LIMIT_MARGIN = .15              # rad kept from the wrist joint's limits when choosing the turn direction
ELBOW_MARGIN = .10                    # rad to the elbow limit at which an assist yields
TUCK_ELBOW_EXTRA = .05                # a tuck's rise stops this much earlier and pulls back first
TUCK_ROUNDS = 4                       # rise / pull-back alternations a tuck may make
TUCK_PHASES = ('lift', 'retract', 'raise')
TUCKED_Z, TUCKED_XY = .04, .06       # m: hand this close to the travel pose counts as tucked


class AssistError(ValueError):
    """The requested assist could not start."""


# parameters that make a retried attempt different from the one that failed (see retry_variants).
VARIANT_KEYS = ('point_mode', 'candidate_rank', 'retract_first', 'torso_by', 'height_shift', 'yaw_offset', 'approach_lift', 'base_shift', 'base_toward',
                'stand_rank', 'max_replans', 'settle_radius', 'heading', 'carry_speed', 'carry_yaw', 'accel',
                'yaw_accel', 'spot', 'open_steps', 'withdraw', 'max_descent', 'arm_carry', 'arm_ramp', 'creep')


def retry_variants(kind, outcome, detail=None):
    """Return the ordered PandaOmron retry parameters for a failed assist."""
    half = math.pi / 2
    if kind == 'grasp':
        if outcome == 'missed':
            return [dict(point_mode='candidate'), dict(point_mode='candidate', candidate_rank=1),
                    dict(point_mode='centroid', height_shift=-.012), dict(point_mode='candidate', candidate_rank=2)]
        if outcome == 'rejected':           # e.g. out of reach from where the base stands
            return [dict(base_toward=.10), dict(base_toward=.18, retract_first=True),
                    dict(retract_first=True, torso_by=.15, base_toward=.10)]
        if outcome in ('arm_limit', 'timeout'):
            return [dict(retract_first=True), dict(retract_first=True, torso_by=.15),
                    dict(retract_first=True, torso_by=.10, base_toward=.10),
                    dict(retract_first=True, base_toward=.18, point_mode='centroid')]
        if outcome == 'dropped':
            return [dict(point_mode='candidate', candidate_rank=0), dict(point_mode='candidate', candidate_rank=1),
                    dict(point_mode='centroid', yaw_offset=half, height_shift=-.01),
                    dict(point_mode='candidate', candidate_rank=2)]
        return [dict(approach_lift=.12), dict(point_mode='candidate', approach_lift=.06), dict(base_shift=[0., .15]),
                dict(base_shift=[0., -.15])]                 # blocked
    if kind == 'nav':
        if outcome == 'dropped':
            return [dict(carry_speed=.12, carry_yaw=.12, accel=.006, yaw_accel=.006)]
        return [dict(stand_rank=1, max_replans=4), dict(stand_rank=2, max_replans=4),
                dict(stand_rank=0, max_replans=6, settle_radius=.35)]
    if kind == 'place':
        if outcome == 'still_held':
            return [dict(open_steps=80, withdraw=.14), dict(open_steps=120, approach_lift=.05)]
        if outcome == 'dropped':
            return [dict(arm_carry=.004, arm_ramp=.001)]
        if outcome == 'repeat':
            return [dict(spot='centre'), dict(spot='centre', max_descent=.3), dict(base_toward=.08)]
        return [dict(spot='centre'), dict(approach_lift=-.07), dict(base_toward=.10), dict(approach_lift=.08)]
    if kind == 'tuck':
        return [dict(arm_carry=.0035, arm_ramp=.001), dict(arm_carry=.0025, arm_ramp=.0008)]
    return []


GRASP_CHOICE_KEYS = ('point_mode', 'candidate_rank', 'height_shift', 'yaw_offset', 'grasp_xy', 'grasp_angle_deg',
                     'grasp_height')


def attempt_signature(params):
    """Identify equivalent retry parameters, excluding bookkeeping fields."""
    p = {k: v for k, v in (params or {}).items() if k not in ('retry', 'gripper')}
    if p.get('point_mode') == 'candidate':
        p.setdefault('candidate_rank', 0)
    return tuple(sorted((k, repr(v)) for k, v in p.items()))


def plan_path(ctrl, origin, goal):
    """Find an A* route, widening the cleared start pocket when inflation blocks the origin."""
    for clear_k in (1, 2, 3):
        path = ctrl._plan_path_astar(origin, goal, clear_k=clear_k)
        if path is not None:
            return path
    return None


def home_point(env, name):
    """World xy(z) of the placement target for an object's home container."""
    from .motion_primitives import container_place_target
    spec = env.specs[name]
    if spec['home'] == 'tray':
        return np.asarray(env.ctrl.obj_pos('c_tray_main'), float)
    return np.asarray(container_place_target(env.env, env.fixtures[spec['home']]), float)


def nearest_region_point(env, name, fixture, base_xy=None):
    """Find the nearest supported placement with 2 cm of footprint clearance."""
    from .motion_primitives import container_place_target, live_regions, _obj_footprint_half
    ctrl, body = env.ctrl, name + '_main'
    centre = np.asarray(container_place_target(env.env, fixture), float)
    region = min(live_regions(env.env, fixture), key=lambda r: float(np.linalg.norm(np.asarray(r[0], float) - centre)),
                 default=None)
    if region is None:
        return centre[:2], dict(mode='centre')
    c, half, rotation = (np.asarray(v, float) for v in region)
    u, v = rotation[:2, 0], rotation[:2, 1]
    u, v = u / max(np.linalg.norm(u), 1e-9), v / max(np.linalg.norm(v), 1e-9)
    fu, fv = _obj_footprint_half(env.env, body, u, v)
    limit = np.maximum(np.array([half[0] - fu - .02, half[1] - fv - .02]), 0.)
    base = np.asarray(ctrl.obj_pos('mobilebase0_base'), float)[:2] if base_xy is None else np.asarray(base_xy, float)[:2]
    relative = np.array([(base - c[:2]) @ u, (base - c[:2]) @ v])
    occupied = []
    for other, spec in env.specs.items():
        if other != name and spec['home'] == env.specs[name]['home'] and env.states[other].get('home'):
            position = np.asarray(env.states[other]['pos'], float)[:2] - c[:2]
            ou, ov = _obj_footprint_half(env.env, other + '_main', u, v)
            occupied.append((np.array([position @ u, position @ v]), np.array([ou + fu + .02, ov + fv + .02])))
    def free(point):
        return all(np.any(np.abs(point - where) >= gap) for where, gap in occupied)
    best = np.clip(relative, -limit, limit)
    if not free(best):
        grid = [np.array([a, b]) for a in np.linspace(-limit[0], limit[0], max(2, int(limit[0] / .01) + 1))
                for b in np.linspace(-limit[1], limit[1], max(2, int(limit[1] / .01) + 1))]
        candidates = [p for p in grid if free(p)]
        if candidates:
            best = min(candidates, key=lambda p: float(np.linalg.norm(p - relative)))
    return c[:2] + best[0] * u + best[1] * v, dict(mode='nearest', occupants=len(occupied))


def stage_target(env, name):
    """Return the planned staging target or select an available staging position."""
    stage = (env.interaction_context().get('stage') or {}).get('target')
    if stage is not None:
        return np.asarray(stage, float)[:2], 'planner'
    row = auto_stage_row(env, name)
    if row is not None:
        return np.asarray(row['target'], float)[:2], 'auto'
    return None, None


AUTO_STAGE_PASSES = ((.03, .30, .03), (.02, .20, 0.), (.015, .12, 0.))   # (gap, min_move, mate_margin)


def auto_stage_row(env, name):
    """Staging spot for ``name`` when the planner requests a stage without a legal target.

    The planner's own target search (stage_preflight.stage_targets: next to a related
    object on its surface, supported, clear of the other objects, a stand with a clear
    lane, positive preference gain) with progressively relaxed spacing. Cached per
    planner decision so navigation and placement use the same spot; recorded in that
    decision as ``auto_stage``. None when even the relaxed search finds nothing."""
    request = getattr(env, '_request', None)
    planner = getattr(env, 'planner', None)
    if request is None or request[0] != 'stage' or request[1] != name or planner is None or not planner.decisions:
        return None
    decision = planner.decisions[-1]
    cache = getattr(env, '_auto_stage', None)
    if cache is None:
        cache = env._auto_stage = {}
    key = (decision.get('decision_id'), name)
    if key in cache:
        return cache[key]
    row = None
    try:
        from .stage_preflight import stage_targets
        remaining = [n for n in env.specs if n != name and not env.states[n].get('home')]
        mates = [b for b in remaining if planner._related(name, b)]
        positions = {n: np.asarray(env.ctrl.obj_pos(n + '_main'), float) for n in env.specs}
        homes = {n: bool(env.states[n].get('home')) for n in env.specs}
        for gap, min_move, margin in AUTO_STAGE_PASSES if mates else ():
            rows = stage_targets(env.ctrl, env.specs, planner.target, name, mates, positions, homes,
                                 planner.surface_at, planner.history, min_move=min_move, limit=1, gap=gap,
                                 mate_margin=margin)
            if rows:
                found = rows[0]
                row = dict(target=np.asarray(found['target'], float).tolist(),
                           stand=np.asarray(found['stand'], float).tolist(), gain=float(found['gain']),
                           source_surface=found.get('source_surface'), gap=gap, min_move=min_move)
                break
    except Exception as exc:
        row = None
        decision['auto_stage_error'] = repr(exc)[:300]
    cache[key] = row
    decision['auto_stage'] = row
    return row


def tray_point(env, name, inset=.035, base_xy=None):
    """Supported, unoccupied tray spot for the object's live footprint, kept
    ``inset`` inside the rim (round items roll off spots right at the edge) and
    as close to the robot as that allows (to ``base_xy`` when given: a planned stand)."""
    from .tray_geometry import tray_frame, collision_points, supported_positions
    ctrl, body = env.ctrl, name + '_main'
    frame = tray_frame(env.env)
    origin, rotation, bounds, interior, tilt = frame
    local = (collision_points(env.env, name) - origin) @ rotation
    current = (np.asarray(ctrl.obj_pos(body), float) - origin) @ rotation
    relative = local[:, :2] - current[:2]
    footprint = np.array([relative.min(0), relative.max(0)])
    low, high = interior[0] - footprint[0], interior[1] - footprint[1]
    if np.any(low > high):
        return None
    margin = np.minimum(inset, (high - low) / 2)
    base = np.asarray(ctrl.obj_pos('mobilebase0_base'), float)
    if base_xy is not None:
        base = np.r_[np.asarray(base_xy, float)[:2], base[2]]
    base_local = (base - origin) @ rotation
    preferred = np.clip(base_local[:2], low + margin, high - margin)
    for point in supported_positions(env.env, body, relative, preferred, frame=frame):
        if np.all(point >= low + margin - 1e-6) and np.all(point <= high - margin + 1e-6):
            return (origin + rotation @ np.r_[point, current[2]])[:2]
    return None


def home_hand_target(env, name, strict=True, base_xy=None, offset=None):
    """Choose a hand position that places the held object's footprint on free space at its home."""
    ctrl, spec, body = env.ctrl, env.specs[name], name + '_main'
    peers = [n for n, s in env.specs.items() if s['home'] == spec['home']]
    slot = sum(1 for n in peers if n != name and env.states[n].get('home'))
    if offset is None:
        hand = np.array(env.env.sim.data.get_site_xpos(SITE), float)
        offset = np.asarray(ctrl.obj_pos(body), float)[:2] - hand[:2]
    offset = np.asarray(offset, float)[:2]
    detail = dict(home=spec['home'], slot=slot, n_slots=len(peers))
    if spec['home'] == 'tray':
        point = tray_point(env, name, base_xy=base_xy)
        detail['tray'] = 'inset' if point is not None else 'centre_fallback'
        if point is not None:
            return point - offset, detail
        on_tray = sorted(n for n, st in env.states.items() if n != name and str(st.get('support') or '') == 'object:c_tray')
        if strict and on_tray:
            raise AssistError('托盘上没有放得下 %s 的空位（托盘上已有 %s）：需要先重新摆放托盘上的物品'
                              % (name, '、'.join(on_tray)))
        return np.asarray(ctrl.obj_pos('c_tray_main'), float)[:2] - offset, detail
    target, extra = nearest_region_point(env, name, env.fixtures[spec['home']], base_xy=base_xy)
    detail.update(extra)
    return np.asarray(target, float)[:2] - offset, detail


def _wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


class TurnCheck:
    """Check rotation clearance for the base, arm and held object at the current pose."""

    def __init__(self, env):
        import mujoco
        from .collision_nav import TranslationPlanner
        from .furniture_guard import joint_geometry
        ctrl = env.ctrl
        self.env = env
        planner = TranslationPlanner.__new__(TranslationPlanner)
        planner.ctrl = ctrl
        _, planner.movable_furniture = joint_geometry(ctrl.env)
        planner.model, planner.data = ctrl.env.sim.model, ctrl.env.sim.data
        planner.fk = mujoco.MjData(planner.model._model)
        planner.forward = mujoco.mj_forward
        m = planner.model
        self.base_robot = {g for g in range(m.ngeom) if (m.geom_id2name(g) or '').startswith(
            ('mobilebase0_', 'robot0_', 'gripper0_'))}
        self.planner = planner

    def clear(self, turn):
        p, ctrl = self.planner, self.env.ctrl
        m = p.model
        p.base = np.asarray(ctrl.obj_pos('mobilebase0_base'), float)[:2].copy()
        p.qpos = np.asarray(p.data.qpos).copy()
        p.jac = ctrl._base_jac()
        held = self.env.observer.held
        p.held_body = held + '_main' if held else None
        p.robot = set(self.base_robot)
        if held:
            prefix = held + '_'
            p.robot |= {g for g in range(m.ngeom) if (m.geom_id2name(g) or '').startswith(prefix)}
        p.last_collision = None
        try:
            return bool(p.turn_clear(float(turn)))
        except Exception:
            return False

    def sweep_clear(self, turn, points):
        """Turn here, then translate through ``points`` at the new heading.

        The routes are orientation-agnostic grid paths; a base that turns and
        then drives on can put a corner into an open drawer the path skirted.
        Stricter than route planning: any penetration of the robot (base, arm,
        held object) into anything but the floor rejects the sweep, because a
        drawer front tolerated by planning still stops the base."""
        p = self.planner
        original = p.contacts_clear
        p.contacts_clear = lambda: self._strict_clear(p)
        try:
            if not p.turn_clear(float(turn)) if self._prepare(p) else True:
                return False
            p.qpos = np.asarray(p.fk.qpos).copy()
            return all(p.exact_clear(np.asarray(point, float)) for point in points)
        except Exception:
            return False
        finally:
            p.contacts_clear = original

    def strict_turn_clear(self, turn):
        p = self.planner
        original = p.contacts_clear
        p.contacts_clear = lambda: self._strict_clear(p)
        try:
            self._prepare(p)
            return bool(p.turn_clear(float(turn)))
        except Exception:
            return False
        finally:
            p.contacts_clear = original

    def _prepare(self, p):
        ctrl, m = self.env.ctrl, p.model
        p.base = np.asarray(ctrl.obj_pos('mobilebase0_base'), float)[:2].copy()
        p.qpos = np.asarray(p.data.qpos).copy()
        p.jac = ctrl._base_jac()
        held = self.env.observer.held
        p.held_body = held + '_main' if held else None
        p.robot = set(self.base_robot)
        if held:
            p.robot |= {g for g in range(m.ngeom) if (m.geom_id2name(g) or '').startswith(held + '_')}
        return True

    @staticmethod
    def _strict_clear(p, depth=.0005):
        for c in p.fk.contact[:p.fk.ncon]:
            if (c.geom1 in p.robot) != (c.geom2 in p.robot) and c.dist < -depth:
                other = c.geom2 if c.geom1 in p.robot else c.geom1
                if 'floor' not in (p.model.geom_id2name(other) or ''):
                    return False
        return True


def headroom(env, name, top_xyz, radius=.03, reach=.6):
    """Free height above an object's top (m, None when nothing is within ``reach``): the lowest hit of five
    upward rays (centre and +-radius in x and y), passing through the robot and the object itself."""
    import mujoco
    sim = env.env.sim
    m, d = sim.model._model, sim.data._data
    body = m.body(name + '_main').id
    robot = ('robot0_', 'gripper0_', 'mobilebase0_')
    best = None
    for dx, dy in ((0., 0.), (radius, 0.), (-radius, 0.), (0., radius), (0., -radius)):
        start = np.array([top_xyz[0] + dx, top_xyz[1] + dy, top_xyz[2] + .003])
        travelled = 0.
        for _ in range(6):
            geom = np.zeros(1, np.int32)
            dist = mujoco.mj_ray(m, d, start, np.array([0., 0., 1.]), None, 1, body, geom)
            if dist < 0 or travelled + dist > reach:
                break
            if m.body(int(m.geom_bodyid[int(geom[0])])).name.startswith(robot):
                travelled += dist + .002
                start = start + np.array([0., 0., dist + .002])
                continue
            best = travelled + dist if best is None else min(best, travelled + dist)
            break
    return best


def _base(env):
    rotation = np.asarray(env.env.sim.data.get_body_xmat('mobilebase0_base')).reshape(3, 3)
    return (np.asarray(env.ctrl.obj_pos('mobilebase0_base'), float)[:2].copy(),
            float(np.arctan2(rotation[1, 0], rotation[0, 0])))


def travel_pose(env, params=None):
    """Travel pose with the hand ahead of the base and the elbow bent."""
    params = params or {}
    position, yaw = _base(env)
    forward = float(params.get('travel_forward', .34))
    # Include initial work surfaces after objects move into lower containers.
    supports = [s.get('support_z') for s in env.states.values() if s.get('support_z') is not None]
    work = getattr(env, 'work_surface_z', None)
    supports += [work] if work is not None else []
    counter = max(supports) if supports else .92
    below = 0.
    held = env.observer.held
    if held:
        low, _ = env.ctrl._obj_z_range(held + '_main')
        centre = float(env.ctrl.obj_pos(held + '_main')[2])
        below = max(0., float(env.env.sim.data.get_site_xpos(SITE)[2]) - (centre + low))
    height = float(params.get('travel_height', max(counter + CARRY_HAND, counter + below + CARRY_CLEARANCE)))
    return np.array([position[0] + forward * math.cos(yaw), position[1] + forward * math.sin(yaw), height])


def hand_local(env):
    """Hand position in the base frame (x forward, y left, z world)."""
    position, yaw = _base(env)
    hand = np.asarray(env.env.sim.data.get_site_xpos(SITE), float)
    offset = hand[:2] - position
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c * offset[0] + s * offset[1], -s * offset[0] + c * offset[1], hand[2]])


def tucked(env):
    """Check the travel pose and the last tuck for the current grip."""
    hand = np.asarray(env.env.sim.data.get_site_xpos(SITE), float)
    rest = travel_pose(env)
    if hand[2] >= rest[2] - TUCKED_Z and float(np.linalg.norm(hand[:2] - rest[:2])) <= TUCKED_XY:
        return True
    last = getattr(env, '_tucked', None)
    return bool(last) and last['held'] == (env.observer.held or '') and \
        float(np.linalg.norm(hand_local(env) - last['hand'])) < .03


class Assist:
    kind = None

    def __init__(self, env, params=None):
        self.env, self.params = env, dict(params or {})
        self.steps, self.phase, self.outcome, self.detail = 0, 'start', None, {}
        robot = env.env.robots[0]
        self.splits = robot._action_split_indexes
        self.arm = robot.part_controllers['right']
        self.neutral = np.asarray(env.action_metadata()['neutral'], np.float32)
        self.grip = float(self.params.get('gripper', self._current_gripper()))
        self._progress = None
        self._last_base = np.zeros(2)
        self._last_yaw = 0.

    # ---- shared readers -------------------------------------------------
    def _current_gripper(self):
        transitions = self.env.rec.transitions
        g0 = self.env.ctrl.g0
        return float(transitions[-1]['action'][g0]) if transitions else -1.

    def base_pose(self):
        data = self.env.env.sim.data
        rotation = np.asarray(data.get_body_xmat('mobilebase0_base')).reshape(3, 3)
        return (np.asarray(self.env.ctrl.obj_pos('mobilebase0_base'), float)[:2].copy(),
                float(np.arctan2(rotation[1, 0], rotation[0, 0])))

    def hand_world(self):
        return np.array(self.env.env.sim.data.get_site_xpos(SITE), float)

    def _origin(self, world):
        return np.asarray(self.arm.world_to_origin_frame(np.asarray(world, float)), float)

    def finger_axis_angle(self):
        data = self.env.env.sim.data
        left = np.asarray(data.get_body_xpos('gripper0_right_leftfinger'), float)
        right = np.asarray(data.get_body_xpos('gripper0_right_rightfinger'), float)
        axis = right[:2] - left[:2]
        return float(math.atan2(axis[1], axis[0]))

    def wrist_turn(self, error, margin=WRIST_LIMIT_MARGIN):
        """Choose an equivalent finger-axis rotation within the wrist joint limits."""
        try:
            model, data = self.env.env.sim.model, self.env.env.sim.data
            joint = model.joint_name2id(WRIST_JOINT)
            q = float(data.qpos[int(model.jnt_qposadr[joint])])
            low, high = (float(v) for v in model.jnt_range[joint])
            # Turning the joint by +d turns a horizontal finger axis by d * (joint axis . z) about +z.
            sign = 1. if float(np.asarray(data.xaxis[joint])[2]) >= 0. else -1.
        except Exception:
            return error
        def inside(turn):
            return low + margin <= q + sign * turn <= high - margin
        if inside(error):
            return error
        other = error - math.copysign(math.pi, error) if error else math.pi
        return other if inside(other) else error

    def request(self, arm=None, base=None, yaw=0., wrist=0., torso=0.):
        action = self.neutral.copy()
        a0, a1 = self.splits['right']
        b0, _ = self.splits['base']
        g0, g1 = self.splits['right_gripper']
        if torso and 'torso' in self.splits:
            action[self.splits['torso'][0]] = float(np.clip(torso, -1., 1.))
        if arm is not None:
            action[a0:a0 + 3] = np.clip(np.asarray(arm, float) / .05, -1., 1.)
        if base is not None:
            action[b0:b0 + 2] = np.clip(base, -BASE_MAX, BASE_MAX)
        action[b0 + 2] = float(np.clip(yaw, -YAW_MAX, YAW_MAX))
        action[a0 + 5] = float(np.clip(wrist / .5, -.5, .5))
        action[g0:g1] = self.grip
        return action

    def drive(self, base, yaw, speed=None, yaw_rate=None, arm=None):
        """Base request with speed and acceleration limits (no step changes:
        an object held only by friction slides out of a jerked gripper)."""
        held = bool(self.env.observer.held)
        speed = float(self.params.get('carry_speed' if held else 'free_speed', CARRY_SPEED if held else FREE_SPEED)
                      if speed is None else speed)
        yaw_rate = float(self.params.get('carry_yaw' if held else 'free_yaw', CARRY_YAW if held else FREE_YAW)
                         if yaw_rate is None else yaw_rate)
        base = np.asarray(base, float)
        norm = float(np.linalg.norm(base))
        if norm > speed:
            base = base * (speed / norm)
        braking = float(np.linalg.norm(base)) < float(np.linalg.norm(self._last_base))
        accel = float(self.params.get('decel' if braking else 'accel', BASE_DECEL if braking else BASE_ACCEL))
        change = base - self._last_base
        size = float(np.linalg.norm(change))
        if size > accel:
            base = self._last_base + change * (accel / size)
        yaw = float(np.clip(yaw, -yaw_rate, yaw_rate))
        braking = abs(yaw) < abs(self._last_yaw)
        step = float(self.params.get('yaw_decel' if braking else 'yaw_accel', YAW_DECEL if braking else YAW_ACCEL))
        yaw = float(np.clip(yaw, self._last_yaw - step, self._last_yaw + step))
        self._last_base, self._last_yaw = base, yaw
        return self.request(arm=arm, base=base, yaw=yaw)

    def stopping(self):
        """True while the base is still decelerating from the last command."""
        return float(np.linalg.norm(self._last_base)) > 1e-3 or abs(self._last_yaw) > 1e-3

    # m the base may move toward an out-of-reach grasp/place target. Off by
    # default: in trials it crept into wall cabinets and straightened the elbow.
    CREEP = 0.

    def start_creep(self, resume):
        """Begin moving the base toward the hand target (phase 'creep').
        Returns False when the creep budget is spent."""
        left = float(self.params.get('creep', self.CREEP)) - getattr(self, '_crept', 0.)
        if left < .02:
            return False
        position, _ = self.base_pose()
        self._creep = dict(start=position.copy(), left=left, resume=resume)
        self.detail['creeps'] = self.detail.get('creeps', 0) + 1
        self.enter('creep')
        return True

    def creep(self, target_xy):
        """Drive slowly so the hand gets over ``target_xy``; the arm goal rides
        along in the base frame. Stops on budget, arrival or contact."""
        position, yaw = self.base_pose()
        moved = float(np.linalg.norm(position - self._creep['start']))
        hand = self.hand_world()
        offset = np.asarray(target_xy, float)[:2] - hand[:2]
        distance = float(np.linalg.norm(offset))
        done = moved >= self._creep['left'] or distance < .008 or self.stalled(distance, 15, .003)
        if done:
            if self.stopping():
                return self.drive(np.zeros(2), 0.)
            self._crept = getattr(self, '_crept', 0.) + moved
            self.detail['crept_m'] = round(self._crept, 3)
            self.enter(self._creep['resume'])
            return None
        c, s = math.cos(yaw), math.sin(yaw)
        local = np.array([c * offset[0] + s * offset[1], -s * offset[0] + c * offset[1]])
        return self.drive(local / max(distance, 1e-9) * min(.08, 2. * distance + .02), 0., speed=.08)

    def start_shift(self, after, toward_xy=None):
        """Shift the base by [forward, left] metres or toward a world XY point before resuming the
        specified phase.
        """
        shift = np.asarray(self.params.get('base_shift') or (0., 0.), float)[:2]
        toward = float(self.params.get('base_toward') or 0.)
        position, yaw = self.base_pose()
        c, s = math.cos(yaw), math.sin(yaw)
        goal = position + np.array([c * shift[0] - s * shift[1], s * shift[0] + c * shift[1]])
        if toward and toward_xy is not None:
            direction = np.asarray(toward_xy, float)[:2] - position
            norm = float(np.linalg.norm(direction))
            if norm > 1e-6:
                goal = goal + direction / norm * toward
        if float(np.linalg.norm(goal - position)) < .01:
            return False
        self._shift = dict(goal=goal, after=after)
        self.detail['base_shift_goal'] = goal.tolist()
        self.enter('shift')
        return True

    def shift_base_goal(self):
        """Where the base will be once the pending shift is done (its current position otherwise)."""
        shift = getattr(self, '_shift', None)
        return np.asarray(shift['goal'], float) if shift else self.base_pose()[0]

    def shift_step(self):
        """One step of the base shift; None once it is done (the phase is then the one after)."""
        position, yaw = self.base_pose()
        offset = self._shift['goal'] - position
        distance = float(np.linalg.norm(offset))
        if distance < .01 or self.stalled(distance, 20, .003):
            if self.stopping():
                return self.drive(np.zeros(2), 0.)
            self.detail['base_shift_error_m'] = round(distance, 3)
            self.enter(self._shift['after'])
            self._shift = None
            return None
        c, s = math.cos(yaw), math.sin(yaw)
        local = np.array([c * offset[0] + s * offset[1], -s * offset[0] + c * offset[1]])
        return self.drive(local / max(distance, 1e-9) * min(.10, 2. * distance + .02), 0., speed=.10)

    def arm_toward(self, world_target, speed=None):
        """Compute an arm-frame increment toward a target in world coordinates."""
        held = bool(self.env.observer.held)
        if speed is None:
            speed = float(self.params.get('arm_carry', ARM_CARRY)) if held else ARM_FAST
        target = self._origin(world_target)
        current = self._origin(self.arm.ref_pos)
        goal = current if self.arm.goal_pos is None else np.asarray(self.arm.goal_pos, float)
        delta = target - goal
        distance = float(np.linalg.norm(delta))
        if distance > speed:
            delta *= speed / distance
        if held:
            last = getattr(self, '_last_arm', np.zeros(3))
            change = delta - last
            size = float(np.linalg.norm(change))
            ramp = float(self.params.get('arm_ramp', ARM_RAMP))
            if size > ramp:
                delta = last + change * (ramp / size)
        self._last_arm = np.asarray(delta, float).copy()
        return delta, float(np.linalg.norm(target - current))

    def stalled(self, value, window, minimum):
        """True once ``value`` has improved by less than ``minimum`` for ``window`` steps."""
        if self._progress is None or self._progress[0] != self.phase:
            self._progress = [self.phase, value, self.steps]
            return False
        if self._progress[1] - value > minimum:
            self._progress[1:] = [value, self.steps]
            return False
        return self.steps - self._progress[2] >= window

    def enter(self, phase):
        self.phase, self._progress = phase, None

    def finish(self, outcome, **detail):
        self.outcome = outcome
        self.detail.update(detail)
        return None

    def step(self):
        """Return the next keyboard-profile request, or None when finished."""
        if self.outcome is not None:
            return None
        limit = int(self.params.get('max_steps', self.MAX_STEPS))
        if self.steps >= limit:
            return self.finish('timeout')
        margin = self.elbow_margin()
        exempt = self.phase in ('shift', 'torso') or (self.phase in TUCK_PHASES and getattr(self, '_retracting', False))
        if margin is not None and margin < ELBOW_MARGIN and self.kind not in ('nav', 'tuck') and not exempt:
            # Fixed-orientation OSC cannot leave a straight elbow; stop before it locks.
            # (Tucking is how a stretched arm gets out of there.)
            return self.finish('arm_limit', phase=self.phase, elbow_margin_rad=margin)
        request = self._step()
        if request is not None:
            self.steps += 1
        return request

    def elbow_margin(self):
        model, data = self.env.env.sim.model, self.env.env.sim.data
        if not hasattr(self, '_elbow'):
            self._elbow = None
            addresses = list(self.env.ctrl.arm_adr)
            for joint in range(model.njnt):
                if len(addresses) > 3 and int(model.jnt_qposadr[joint]) == int(addresses[3]) and model.jnt_limited[joint]:
                    self._elbow = (int(model.jnt_qposadr[joint]), float(model.jnt_range[joint, 0]),
                                   float(model.jnt_range[joint, 1]))
        if self._elbow is None:
            return None
        address, low, high = self._elbow
        # Only the straight-elbow end locks fixed-orientation OSC.
        return high - float(data.qpos[address])

    def reach(self, world_xy):
        position, _ = self.base_pose()
        return float(np.linalg.norm(np.asarray(world_xy, float)[:2] - position))

    def _rest_world(self):
        return travel_pose(self.env, self.params)

    def _tuck(self, after):
        """Phases lift -> retract -> raise into the travel pose. Returns the
        next request, or None once done (the phase is then ``after``)."""
        clearance = float(self.params.get('clear_height', self._rest_world()[2] - .04))
        if self.phase == 'lift' and not hasattr(self, '_sweep_clear'):
            self._sweep_clear = held_sweep_clearance(self.env, self.env.observer.held, self.hand_world(),
                                                     self._rest_world())
            if self._sweep_clear is not None:
                self.detail['sweep_clear_height'] = round(self._sweep_clear, 3)
        if getattr(self, '_sweep_clear', None) is not None:
            clearance = max(clearance, min(self._sweep_clear, self._rest_world()[2]))
        if self.phase == 'lift':
            # A short rise clears the counter / container rim. The arm is NOT
            # raised to travel height while stretched out: that is where the
            # fixed-orientation OSC runs into its elbow limit and locks.
            hand = self.hand_world()
            margin = self.elbow_margin()
            rounds = getattr(self, '_lift_rounds', 0)
            if hand[2] >= clearance - .015:
                self.enter('retract')
            elif margin is not None and margin < ELBOW_MARGIN + TUCK_ELBOW_EXTRA and rounds < TUCK_ROUNDS:
                self._lift_rounds, self._lift_cut = rounds + 1, True
                self.detail['elbow_cut_rounds'] = rounds + 1
                self.enter('retract')
            else:
                delta, remaining = self.arm_toward([hand[0], hand[1], clearance])
                if self.stalled(remaining, 20, .004):
                    self.enter('retract')
                else:
                    return self.request(arm=delta)
        if self.phase == 'retract':
            # Pull the hand straight back over the base at its current height...
            hand = self.hand_world()
            rest = self._rest_world()
            delta, remaining = self.arm_toward([rest[0], rest[1], hand[2]])
            if remaining < .03 or self.stalled(remaining, 20, .004):
                if (remaining >= .03 and getattr(self, '_lift_cut', False) and hand[2] < clearance - .015
                        and getattr(self, '_lift_rounds', 0) < TUCK_ROUNDS):
                    # Blocked going back (a drawer wall) after an elbow cut: rise a bit more from closer in.
                    self._lift_cut = False
                    self.enter('lift')
                    return self._tuck(after)
                self.detail['retract_error_m'] = remaining
                self.enter('raise')
            else:
                return self.request(arm=delta)
        if self.phase == 'raise':
            # ...then bring it up to the tucked travel pose.
            delta, remaining = self.arm_toward(self._rest_world())
            if remaining < .03 or self.stalled(remaining, 20, .004):
                self.detail['travel_pose_error_m'] = remaining
                self.enter(after)
            else:
                return self.request(arm=delta)
        return None

    def describe(self):
        return dict(schema=SCHEMA, kind=self.kind, phase=self.phase, steps=self.steps,
                    outcome=self.outcome, detail=self.detail)


class NavAssist(Assist):
    """Drive the base along the advisory A* route to a stand, then face the target."""
    kind = 'nav'
    MAX_STEPS = 3200

    def __init__(self, env, params=None):
        super().__init__(env, params)
        ctrl = env.ctrl
        target = self.params.get('target')
        facing = self.params.get('facing')
        rank = self.params.get('stand_rank')
        if target is None:
            context = env.interaction_context()
            target = context.get('stand') if not self.params.get('object') and rank is None else None
            name = self.params.get('object') or context.get('target') or env.observer.held
            held = bool(name) and env.observer.held == name
            stage = context.get('stage') or {}
            staging = bool(held and getattr(env, '_request', None) and env._request[0] == 'stage'
                           and env._request[1] == name)
            if facing is None and name in env.states:
                if staging:
                    facing, source = stage_target(env, name)
                    self.detail['stage_source'] = source
                    if facing is None:
                        raise AssistError('没有可用的暂存落点；请手动选择位置')
                    if stage.get('target') is None:
                        target = None
                        if source == 'auto' and rank is None:
                            target = auto_stage_row(env, name)['stand']
                elif held:
                    facing = self._home_xy(name)
                else:
                    facing = env.states[name]['pos'][:2]
            if target is None and facing is not None:
                target = self._find_stand(name, held, facing, rank=int(rank or 0))
            if target is None:
                raise AssistError('当前没有可用的导航站位；请手动驾驶到目标附近')
        self.held_at_start = env.observer.held
        variant = {k: self.params[k] for k in VARIANT_KEYS if k in self.params}
        if variant:
            self.detail['variant'] = variant
        self.goal = np.asarray(target, float)[:2]
        self.facing = None if facing is None else np.asarray(facing, float)[:2]
        context_name = self.params.get('object') or env.interaction_context().get('target')
        distance = self.params.get('grasp_distance')
        self.close_in = (None if distance is None or env.observer.held or self.facing is None or not context_name
                         else float(distance))
        origin, _ = self.base_pose()
        path = plan_path(ctrl, origin, self.goal)
        if path is None:
            raise AssistError('规划不出到该站位的路线；请手动驾驶或换一个目标点')
        self.path = [np.asarray(p, float)[:2] for p in path] or [self.goal]
        if np.linalg.norm(self.path[-1] - self.goal) > 1e-6:
            self.path.append(self.goal)
        self.index = 0
        self.total_length = float(sum(np.linalg.norm(b - a) for a, b in zip([origin] + self.path[:-1], self.path)))
        self.turn_check, self._turn_cache, self._arrival = None, None, {}
        self._final_locked, self._final_check_step = False, None
        self._replans, self._locked_heading = 0, None
        self._stage = None
        # The travel pose is its own step (TuckAssist, recommended before the
        # drive); started from another pose, navigation still tucks first.
        ready = tucked(env)
        self.detail.update(goal=self.goal.tolist(), facing=None if self.facing is None else self.facing.tolist(),
                           waypoints=len(self.path), start=origin.tolist(), path_length_m=self.total_length,
                           heading=self.params.get('heading', 'forward'), tucked_at_start=ready)
        self.enter('lift' if self.params.get('tuck', True) and not ready else 'drive')

    def _find_stand(self, name, held, facing, rank=0):
        """Stand near the destination (or object) with an A* route from here (the ``rank``-th such)."""
        from .navigation_cost import destination_stands
        from .pick_approach import geometric_grasp_stands
        from .scene_placement import LayoutSampler
        ctrl = self.env.ctrl
        origin, _ = self.base_pose()
        if held:
            fixture = None
            spec = self.env.specs.get(name, {})
            stage = stage_target(self.env, name)[0] if self.detail.get('stage_source') else None
            if stage is None and spec.get('home') in self.env.fixtures:
                fixture = self.env.fixtures[spec['home']]
            stands = destination_stands(ctrl, np.r_[np.asarray(facing, float)[:2], 0.], fixture)
        else:
            sampler = LayoutSampler(self.env.env, ctrl, list(self.env.specs.values()))
            stands = geometric_grasp_stands(sampler, self.env.states[name]['pos'])
        found = 0
        for stand in stands:
            stand = np.asarray(stand, float)[:2]
            if np.linalg.norm(stand - np.asarray(facing, float)[:2]) > .70:
                continue
            if plan_path(ctrl, origin, stand) is not None:
                if found == rank:
                    self.detail['stand_source'] = 'searched' if not rank else 'searched_rank_%d' % rank
                    return stand
                found += 1
        return None

    def _home_xy(self, name):
        return home_point(self.env, name)[:2]

    def arrive(self, **detail):
        """Ramp the base command down to zero before reporting arrival."""
        self._arrival = detail
        self.enter('settle')
        return self._step()

    def _lookahead(self, position, distance):
        """Point ``distance`` metres ahead along the remaining path."""
        left, here = distance, position
        for point in self.path[self.index:]:
            step = float(np.linalg.norm(point - here))
            if step >= left:
                return here + (point - here) * (left / max(step, 1e-9))
            left -= step
            here = point
        return here

    def _desired_heading(self, position, remaining, yaw):
        """(heading, locked). Long legs face the direction of travel so the
        base camera sees the route. Within FINAL_WINDOW metres the base turns
        to the stand heading (which faces the target) at the first point where
        a sweep check shows it can turn AND drive the rest of the way at that
        heading; from then on the heading is locked. Turning late, next to the
        counter, is what stalled bases against open drawers. Without a clear
        point the base keeps its heading and turns at the stand (face phase)."""
        if self._locked_heading is not None:
            return self._locked_heading, True
        final = self._final_heading()
        if self._final_locked and final is not None:
            return final, True
        if final is not None and remaining < float(self.params.get('final_window', FINAL_WINDOW)):
            turn = _wrap(final - yaw)
            if abs(turn) < .05:
                self._final_locked = True
                return final, True
            if self._final_check_step is None or self.steps - self._final_check_step >= 15:
                self._final_check_step = self.steps
                self.detail['final_checks'] = self.detail.get('final_checks', 0) + 1
                route = self._final_route(turn)
                if route is not None:
                    self.path, self.index = route, 0
                    self._final_locked = True
                    self.detail['final_locked_at_m'] = round(remaining, 2)
                    return final, True
        if self.total_length < float(self.params.get('long_leg', LONG_LEG)) or remaining < .5:
            return None, False
        ahead = self._lookahead(position, .6) - position
        if np.linalg.norm(ahead) < .2:
            return None, False
        return math.atan2(ahead[1], ahead[0]), False

    def _final_heading(self):
        if self.facing is None:
            return None
        offset = self.facing - self.goal
        return math.atan2(offset[1], offset[0]) if np.linalg.norm(offset) > .05 else None

    def _final_route(self, turn):
        """Path from here to the stand for a base turned by ``turn`` now.

        The turn must sweep clear in place (strict contact rule) and the rest
        of the way is re-planned for the robot's real footprint at the stand
        heading (TranslationPlanner: exact geometry + 5.5 cm margin), not the
        orientation-agnostic grid route."""
        if self.turn_check is None:
            self.turn_check = TurnCheck(self.env)
        if not self.turn_check.strict_turn_clear(turn):
            return None
        return self._exact_route(turn)

    def _exact_route(self, turn=0.):
        from .collision_nav import TranslationPlanner
        held = self.env.observer.held
        try:
            planner = TranslationPlanner(self.env.ctrl, self.goal, yaw_offset=float(turn),
                                         held_body=held + '_main' if held else None)
            route = planner.plan()
            if not route and (planner.last_plan_failure or {}).get('goal_connected') is False:
                route = self._route_behind(planner)
        except Exception:
            return None
        if not route:
            return None
        return [np.asarray(point, float)[:2] for point in route]

    def _route_behind(self, planner):
        """Plan a route to a clearance point behind the final stand."""
        away = self.goal - self.facing if self.facing is not None else self.base_pose()[0] - self.goal
        base = math.atan2(away[1], away[0]) if np.linalg.norm(away) > 1e-6 else 0.
        goal = planner.goal.copy()
        tries = 0
        for radius in np.arange(.04, float(self.params.get('behind_max', .32)) + 1e-6, .04):
            angles = sorted((base + k * math.pi / 8 for k in range(16)), key=lambda a: abs(_wrap(a - base)))
            for angle in angles:
                point = goal + radius * np.array([math.cos(angle), math.sin(angle)])
                if not planner.exact_clear(point):
                    continue
                planner.goal = point
                route = planner.plan()
                planner.goal = goal
                tries += 1
                if route:
                    self.detail['route_behind_m'] = round(float(radius), 2)
                    return list(route) + [goal]
                if tries >= 3:
                    return None
        return None

    def _staged_route(self, position, yaw):
        """Try a two-leg approach through a clearance point before the final stand."""
        from .collision_nav import TranslationPlanner
        final = self._final_heading()
        if final is None or abs(_wrap(final - yaw)) < .3:
            return None
        turn = _wrap(final - yaw)
        held = self.env.observer.held
        body = held + '_main' if held else None
        try:
            first = TranslationPlanner(self.env.ctrl, self.goal, held_body=body)
            second = TranslationPlanner(self.env.ctrl, self.goal, yaw_offset=turn, held_body=body)
        except Exception:
            return None
        ys, xs = np.nonzero(~first.grid)
        cells = first.point(np.column_stack((xs, ys)))
        near = np.linalg.norm(cells - position, axis=1)
        order = np.argsort(np.linalg.norm(cells - self.goal, axis=1))
        picked = []
        for i in order:
            if near[i] < .15 or near[i] > float(self.params.get('stage_radius', 1.5)):
                continue
            if any(np.linalg.norm(cells[i] - q) < .25 for q in picked):
                continue
            picked.append(cells[i])
            if len(picked) >= int(self.params.get('stage_points', 8)):
                break
        base, qpos = second.base.copy(), second.qpos.copy()
        for point in picked:
            second.base, second.qpos = base, qpos.copy()
            if not first.exact_clear(point) or not self._rebase(second, point):
                continue
            original = second.contacts_clear
            second.contacts_clear = lambda: TurnCheck._strict_clear(second)
            try:
                turnable = bool(second.turn_clear(-turn))
            finally:
                second.contacts_clear = original
            if not turnable:
                continue
            leg = second.plan()
            if not leg and (second.last_plan_failure or {}).get('goal_connected') is False:
                leg = self._route_behind(second)
            if not leg:
                continue
            first.goal = np.asarray(point, float)
            way = first.plan()
            first.goal = self.goal
            if way:
                return ([np.asarray(q, float)[:2] for q in way], np.asarray(point, float),
                        [np.asarray(q, float)[:2] for q in leg], final)
        return None

    def _rebase(self, planner, xy):
        """Move a TranslationPlanner's start to ``xy`` (same heading); False if the base does not fit there."""
        xy = np.asarray(xy, float)
        if not planner.exact_clear(xy):
            return False
        ctrl = self.env.ctrl
        delta = np.linalg.solve(planner.jac, xy - planner.base)
        planner.qpos = planner.qpos.copy()
        planner.qpos[ctrl.bf] += delta[0]
        planner.qpos[ctrl.bs] += delta[1]
        if planner.held_body:
            adr = ctrl._obj_qadr(planner.held_body)
            if adr is not None:
                planner.qpos[adr:adr + 2] += xy - planner.base
        planner.base = xy.copy()
        return True

    def _sweep_points(self, position, horizon):
        """Points every 5 cm along the remaining path, up to ``horizon`` metres."""
        points, left, here = [], horizon, position
        for point in self.path[self.index:]:
            step = float(np.linalg.norm(point - here))
            n = max(1, int(math.ceil(min(step, left) / .05)))
            for k in range(1, n + 1):
                fraction = min(step, left) / max(step, 1e-9) * k / n
                points.append(here + (point - here) * fraction)
            left -= step
            if left <= 0:
                break
            here = point
        return points

    def _turn_allowed(self, turn, position, horizon=1.0):
        if not self.params.get('turn_check', True):
            return True
        cache = self._turn_cache
        if (cache is not None and self.steps - cache['step'] < 10 and np.linalg.norm(position - cache['at']) < .1
                and (cache['ok'] and abs(turn) <= abs(cache['turn']) + .05 or not cache['ok'])):
            return cache['ok']
        if self.turn_check is None:
            self.turn_check = TurnCheck(self.env)
        ok = self.turn_check.sweep_clear(turn, self._sweep_points(position, horizon))
        self._turn_cache = dict(step=self.steps, at=position.copy(), turn=turn, ok=ok)
        self.detail['turn_checks'] = self.detail.get('turn_checks', 0) + 1
        if not ok:
            self.detail['turn_denied'] = self.detail.get('turn_denied', 0) + 1
        return ok

    def _log_heading(self, yaw, desired):
        if desired is None:
            return
        self.detail['heading_steps'] = self.detail.get('heading_steps', 0) + 1
        if abs(_wrap(desired - yaw)) < .35:
            self.detail['aligned_steps'] = self.detail.get('aligned_steps', 0) + 1

    def target_view(self):
        """Where the facing target lands in the base camera (None if behind)."""
        if self.facing is None:
            return None
        try:
            from pamm.scene_setup import CAM_BASE
            model, data = self.env.env.sim.model, self.env.env.sim.data
            cam = model.camera_name2id(CAM_BASE)
            position = np.asarray(data.cam_xpos[cam], float)
            rotation = np.asarray(data.cam_xmat[cam], float).reshape(3, 3)
            z = float(self.env.states.get(self.env.observer.held or '', {}).get('support_z') or .9)
            point = np.r_[self.facing, z]
            local = rotation.T @ (point - position)
            if local[2] >= 0:
                return dict(visible=False, behind=True)
            fovy = math.radians(float(model.cam_fovy[cam]))
            f = .5 / math.tan(fovy / 2)
            u, v = .5 + f * local[0] / -local[2], .5 - f * local[1] / -local[2]
            return dict(visible=bool(0 <= u <= 1 and 0 <= v <= 1), u=round(float(u), 3), v=round(float(v), 3))
        except Exception as exc:
            return dict(error=type(exc).__name__)

    def _step(self):
        position, yaw = self.base_pose()
        if getattr(self, 'held_at_start', None) and self.env.observer.held != self.held_at_start:
            return self.finish('dropped', phase=self.phase, at=position.tolist(), object=self.held_at_start)
        if self.phase in TUCK_PHASES:
            request = self._tuck('drive')
            if request is not None:
                return request
        if self.phase == 'drive':
            while self.index < len(self.path) - 1 and np.linalg.norm(self.path[self.index] - position) < .12:
                self.index += 1
            waypoint = self.path[self.index]
            error = waypoint - position
            remaining = float(np.linalg.norm(error)) + sum(
                float(np.linalg.norm(b - a)) for a, b in zip(self.path[self.index:], self.path[self.index + 1:]))
            last = self.index == len(self.path) - 1
            if last and self._stage is not None and np.linalg.norm(error) < .06:
                # at the turning point of a staged route: turn in place to the stand heading, then the second leg
                stage, self._stage = self._stage, None
                self.path, self.index, self._locked_heading = stage['route'], 0, stage['heading']
                return self._step()
            if last and np.linalg.norm(error) < float(self.params.get('tolerance', .04)):
                self.enter('face')
            else:
                c, s = math.cos(yaw), math.sin(yaw)
                local = np.array([c * error[0] + s * error[1], -s * error[0] + c * error[1]])
                desired, locked = self._desired_heading(position, remaining, yaw)
                turn = 0. if desired is None else _wrap(desired - yaw)
                if abs(turn) > .05 and not locked and not self._turn_allowed(turn, position, min(1., remaining)):
                    turn = 0.
                # Turn in place when the heading error is large (a cleared
                # sweep); smaller corrections happen while translating.
                turning = abs(turn) > TURN_IN_PLACE
                if turning:
                    self._progress = None
                elif self.stalled(remaining, 40, .02):
                    radius = max(float(self.params.get('settle_radius', .25)),
                                 float(self.detail.get('route_behind_m') or 0.) + .05)
                    if remaining < radius:
                        # Pressed against its own stand: accept and settle the heading.
                        self.detail['settled_short_m'] = remaining
                        self.enter('face')
                        return self._step()
                    if self._replans < int(self.params.get('max_replans', 2)):
                        # Back off and replan at the current heading.
                        self._replans += 1
                        self.detail['replans'] = self._replans
                        direction = -self._last_base
                        if np.linalg.norm(direction) < 1e-6:
                            direction = -local
                        self._backoff = dict(steps=0, direction=direction / max(np.linalg.norm(direction), 1e-9),
                                             yaw=yaw)
                        self.enter('backoff')
                        return self._step()
                    return self.finish('stuck', remaining_m=remaining, at=position.tolist())
                command = np.zeros(2) if turning else local * (2.5 if last else 6.)
                decel = float(self.params.get('decel', BASE_DECEL)) * 20.
                cap = math.sqrt(2. * decel * max(remaining - .02, 0.)) + .03
                norm = float(np.linalg.norm(command))
                if norm > cap:
                    command = command * (cap / norm)
                self._log_heading(yaw, desired)
                return self.drive(command, 1.6 * turn)
        if self.phase == 'backoff':
            back = self._backoff
            back['steps'] += 1
            if back['steps'] <= int(self.params.get('backoff_steps', 20)):
                return self.drive(back['direction'] * .12, 0., speed=.12)
            if self.stopping():
                return self.drive(np.zeros(2), 0.)
            # Re-plan for the real footprint; if no route exists at this
            # heading (a base turned into a corner), try other headings that
            # can be reached by a cleared in-place turn.
            towards = self.goal - position
            options = [0.]
            if np.linalg.norm(towards) > .05:
                options.append(_wrap(math.atan2(towards[1], towards[0]) - yaw))
            final = self._final_heading()
            if final is not None:
                options.append(_wrap(final - yaw))
            options += [.5, -.5, 1., -1., 1.57, -1.57]
            if self.turn_check is None:
                self.turn_check = TurnCheck(self.env)
            for turn in options:
                if abs(turn) > .05 and not self.turn_check.strict_turn_clear(turn):
                    continue
                route = self._exact_route(turn)
                if route is not None:
                    self.path, self.index, self._stage = route, 0, None
                    self._final_locked, self._locked_heading = True, yaw + turn
                    self.detail.setdefault('replan_turns', []).append(round(float(turn), 2))
                    self.enter('drive')
                    return self.drive(np.zeros(2), 0.)
            staged = self._staged_route(position, yaw)
            if staged is not None:
                first, point, second, heading = staged
                self.path, self.index = first, 0
                self._final_locked, self._locked_heading = True, yaw
                self._stage = dict(route=second, heading=heading)
                self.detail.setdefault('staged_turns', []).append(dict(at=np.round(point, 3).tolist(),
                                                                       turn=round(float(_wrap(heading - yaw)), 2)))
                self.enter('drive')
                return self.drive(np.zeros(2), 0.)
            return self.finish('stuck', remaining_m=float(np.linalg.norm(self.goal - position)),
                               at=position.tolist(), reason='no_exact_route_after_backoff')
        if self.phase == 'close':
            offset = self.facing - position
            distance = float(np.linalg.norm(offset))
            if distance <= self.close_in or self.stalled(distance, 15, .004):
                return self.arrive(error_m=float(np.linalg.norm(self.goal - position)), object_distance_m=distance)
            c, s = math.cos(yaw), math.sin(yaw)
            local = np.array([c * offset[0] + s * offset[1], -s * offset[0] + c * offset[1]])
            desired = math.atan2(offset[1], offset[0])
            command = local / max(np.linalg.norm(local), 1e-9) * min(.3, 2. * (distance - self.close_in) + .08)
            return self.drive(command, 1.6 * _wrap(desired - yaw))
        if self.phase == 'face':
            if self.facing is None:
                return self.arrive(error_m=float(np.linalg.norm(self.goal - position)))
            desired = math.atan2(self.facing[1] - position[1], self.facing[0] - position[0])
            error = _wrap(desired - yaw)
            if abs(error) < .06:
                if self.close_in is not None and np.linalg.norm(self.facing - position) > self.close_in + .02:
                    self.detail['yaw_error'] = error
                    self.enter('close')
                    return self._step()
                return self.arrive(error_m=float(np.linalg.norm(self.goal - position)), yaw_error=error)
            if self.stalled(abs(error), 40, .02):
                return self.finish('stuck', yaw_error=error, at=position.tolist())
            # Hold the stand while turning: the base centre is off the yaw axis.
            offset = self.goal - position
            c, s = math.cos(yaw), math.sin(yaw)
            local = np.array([c * offset[0] + s * offset[1], -s * offset[0] + c * offset[1]]) * 2.5
            return self.drive(np.clip(local, -.25, .25), 1.6 * error)
        if self.phase == 'settle':
            if self.stopping():
                return self.drive(np.zeros(2), 0.)
            self.detail.update(target_view=self.target_view())
            return self.finish('arrived', **self._arrival)
        return self.finish('arrived')


class GraspAssist(Assist):
    """Straight-line reach to the grasp point, close, lift, and report the truth."""
    kind = 'grasp'
    MAX_STEPS = 420

    def __init__(self, env, params=None):
        super().__init__(env, params)
        if env.observer.held:
            raise AssistError('夹爪里已有物品；先放下再抓取')
        hand = self.hand_world()
        name = self.params.get('object')
        candidates = [n for n, s in env.states.items() if not s.get('home')] or list(env.states)
        if name is None:
            requested = env._request[1] if getattr(env, '_request', None) else None
            near = min(candidates, key=lambda n: float(np.linalg.norm(np.asarray(env.states[n]['pos'])[:2] - hand[:2])))
            reach = lambda n: float(np.linalg.norm(np.asarray(env.states[n]['pos'])[:2] - hand[:2]))
            if requested in env.states and self.reach(env.states[requested]['pos']) <= float(
                    self.params.get('max_reach', MAX_REACH)):
                name = requested
            else:
                name = requested if requested in env.states and reach(requested) < reach(near) + .15 else near
        if name not in env.states:
            raise AssistError('未知的抓取目标')
        centre = np.asarray(env.ctrl.obj_pos(name + '_main'), float)
        from .tray_geometry import collision_points
        cloud = collision_points(env.env, name)
        candidate = None
        if self.params.get('point_mode') == 'centroid':
            centre = np.r_[(cloud[:, :2].min(0) + cloud[:, :2].max(0)) / 2, centre[2]]
        elif self.params.get('point_mode') == 'candidate':
            # Retry variant: a grasp ranked on the object's material (grasp_candidates).
            from .grasp_candidates import grasp_candidates
            rank = int(self.params.get('candidate_rank', 0))
            options = grasp_candidates(env.env, name, support_z=env.states[name].get('support_z'))
            if len(options) <= rank:
                raise AssistError('物体上找不到第 %d 种可用的抓取位置' % (rank + 1))
            candidate = options[rank]
            centre = np.r_[candidate['xy'], centre[2]]
        explicit = self.params.get('grasp_xy') is not None
        if explicit:
            # An operator (person or agent) names the grasp point directly.
            centre = np.r_[np.asarray(self.params['grasp_xy'], float)[:2], centre[2]]
        # Retry variants may move the base first (phase 'shift'); reach is judged from where it will stand.
        shifting = self.start_shift('open', toward_xy=centre[:2])
        reach = float(np.linalg.norm(centre[:2] - self.shift_base_goal()))
        if reach > float(self.params.get('max_reach', MAX_REACH)):
            raise AssistError('底盘离目标物 %.2f 米，超过手臂的舒适范围；请再靠近一些' % reach)
        low, high = env.ctrl._obj_z_range(name + '_main')
        support = env.states[name].get('support_z')
        floor = (support if support is not None else centre[2] + low) + .012
        # Mid-height when the fingers can straddle it; otherwise as deep as they reach.
        height = max(centre[2] + low + float(self.params.get('height_fraction', .5)) * (high - low),
                     centre[2] + high - FINGER_DEPTH, floor)
        if candidate is not None:
            height = candidate['height']
        if self.params.get('grasp_height') is not None:
            height = float(self.params['grasp_height'])
        height = max(height + float(self.params.get('height_shift', 0.)), floor)
        # Keep the operator's chosen point when the hand is already over the object.
        keep = (np.linalg.norm(centre[:2] - hand[:2]) < float(self.params.get('keep_radius', .035))
                and candidate is None and not explicit)
        xy = hand[:2] if keep and not self.params.get('centre', False) else centre[:2]
        self.name, self.point = name, np.array([xy[0], xy[1], height])
        # Approach height just above the object: reach is longest when low.
        # Fingertips only need to clear the top; any higher and a far, raised
        # elbow reaches into the wall cabinets above the counter.
        top = candidate['top'] if candidate is not None else centre[2] + high
        if self.params.get('headroom_check', True):
            room = headroom(env, name, np.r_[centre[:2], top])
            self.detail['headroom_m'] = None if room is None else round(room, 3)
            if room is not None and room < float(self.params.get('headroom_min', HEADROOM_MIN)):
                raise AssistError('物体上方只有 %.0f cm 空间（在吊柜或层板下），从上往下抓放不下手；请手动处理'
                                  % (100 * room))
        self.above = float(max(top + float(self.params.get('clearance', .03)), height + .04)
                           + float(self.params.get('approach_lift', 0.))) if not keep else float(hand[2])
        self.detail.update(object=name, point=self.point.tolist(), kept_operator_xy=bool(keep))
        # Close the fingers across the object's narrowest horizontal direction.
        points = cloud[:, :2]
        points = points - points.mean(0)
        values, vectors = np.linalg.eigh(points.T @ points / max(len(points), 1))
        narrow = vectors[:, 0]
        self.closing_angle = (candidate['angle'] if candidate is not None else float(math.atan2(narrow[1], narrow[0]))) \
            + float(self.params.get('yaw_offset', 0.))
        if self.params.get('grasp_angle_deg') is not None:
            self.closing_angle = math.radians(float(self.params['grasp_angle_deg']))
        if candidate is not None:
            self.detail['candidate'] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in candidate.items()}
        self.elongation = float(math.sqrt(max(values[1], 1e-12) / max(values[0], 1e-12)))
        self.detail.update(elongation=round(self.elongation, 2))
        variant = {k: self.params[k] for k in VARIANT_KEYS if k in self.params}
        if variant:
            self.detail['variant'] = variant
        self.grip = -1.
        self.counter = 0
        self._pre = [phase for phase, wanted in (('retract', bool(self.params.get('retract_first'))),
                                                 ('torso', self.params.get('torso_by') is not None),
                                                 ('shift', shifting)) if wanted]
        self._next_pre()

    def _next_pre(self):
        while self._pre:
            phase = self._pre.pop(0)
            if phase == 'retract':
                # Tuck phases are named lift/retract/raise; the grasp's own lift after closing is also 'lift',
                # so they run only while this flag is set.
                self._retracting = True
                self.enter('lift')
                return
            if phase == 'torso':
                model, data = self.env.env.sim.model, self.env.env.sim.data
                self._torso_adr = int(model.jnt_qposadr[model.joint_name2id('mobilebase0_joint_torso_height')])
                low, high = (float(v) for v in model.jnt_range[model.joint_name2id('mobilebase0_joint_torso_height')])
                self._torso_goal = float(np.clip(float(data.qpos[self._torso_adr]) + float(self.params['torso_by']),
                                                 low, high - .01))
                self.enter('torso')
                return
            if phase == 'shift':
                self.enter('shift')
                return
        self.enter('open')

    def wrist_error(self):
        error = _wrap(self.closing_angle - self.finger_axis_angle())
        # Fingers are symmetric: a half turn is the same grasp.
        if error > math.pi / 2:
            error -= math.pi
        elif error < -math.pi / 2:
            error += math.pi
        return self.wrist_turn(error)

    def _step(self):
        if getattr(self, '_retracting', False) and self.phase in TUCK_PHASES:
            request = self._tuck('retracted')
            if request is not None:
                return request
            self._retracting = False
            self._next_pre()
        if self.phase == 'torso':
            error = self._torso_goal - float(self.env.env.sim.data.qpos[self._torso_adr])
            if abs(error) < .005 or self.stalled(abs(error), 30, .002):
                self.detail['torso_error_m'] = round(error, 3)
                self._next_pre()
            else:
                return self.request(torso=float(np.clip(error / .02, -1., 1.)))
        if self.phase == 'shift':
            request = self.shift_step()
            if request is not None:
                return request
        hand = self.hand_world()
        if self.phase == 'open':
            self.counter += 1
            if self.counter > (8 if self._current_gripper() >= 0 else 1):
                self.enter('rise')
            return self.request()
        if self.phase == 'rise':
            # Go to the approach height where the hand is (up OR down) before any
            # sideways motion: a diagonal from the tucked pose runs the wrist
            # into wall cabinets above the counter.
            if abs(hand[2] - self.above) < .01:
                self.enter('orient' if self.elongation > 1.25 and abs(self.wrist_error()) > .17 else 'align')
            else:
                delta, remaining = self.arm_toward([hand[0], hand[1], self.above])
                if self.stalled(remaining, 15, .004):
                    self.above = float(hand[2])
                    self.enter('orient' if self.elongation > 1.25 and abs(self.wrist_error()) > .17 else 'align')
                else:
                    return self.request(arm=delta)
        if self.phase == 'orient':
            error = self.wrist_error()
            if abs(error) < .05:
                self.detail['wrist_error_rad'] = error
                self.enter('align')
            elif self.stalled(abs(error), 25, .01):
                self.detail['wrist_error_rad'] = error
                self.enter('align')
            else:
                return self.request(wrist=float(np.clip(1.5 * error, -.25, .25)))
        if self.phase == 'align':
            target = [self.point[0], self.point[1], self.above]
            delta, remaining = self.arm_toward(target)
            offset = float(np.linalg.norm(hand[:2] - self.point[:2]))
            if offset < .008:
                self.enter('descend')
            elif self.stalled(remaining, 25, .004):
                if offset > .02:
                    if self.start_creep('align'):
                        return self._step()
                    return self.finish('blocked', phase='align', remaining_m=remaining)
                self.detail['align_offset_m'] = offset
                self.enter('descend')
            else:
                return self.request(arm=delta)
        if self.phase == 'creep':
            request = self.creep(self.point[:2])
            if request is not None:
                return request
            return self._step()
        if self.phase == 'descend':
            delta, remaining = self.arm_toward(self.point, ARM_SLOW * 1.5)
            if remaining < .006 or self.stalled(remaining, 14, .003):
                self.detail['descend_error_m'] = remaining
                self.counter = 0
                self.grip = 1.
                self.enter('close')
            else:
                return self.request(arm=delta)
        if self.phase == 'close':
            self.counter += 1
            if self.counter > 16:
                self.lift_to = hand[2] + float(self.params.get('lift', .10))
                self.enter('lift')
            return self.request()
        if self.phase == 'lift':
            delta, remaining = self.arm_toward([hand[0], hand[1], self.lift_to], min(ARM_SLOW * 2, ARM_CARRY))
            if remaining < .01 or self.stalled(remaining, 20, .004):
                held = self.env.observer.held == self.name
                return self.finish('grasped' if held else 'missed', held=self.env.observer.held)
            return self.request(arm=delta)
        return self.finish('missed')


# Steps the place assist waits, arm still, for a released object to come to rest.
SETTLE_STEPS = 30


class PlaceAssist(Assist):
    """Lower the held object until it is supported, open, and withdraw upward."""
    kind = 'place'
    MAX_STEPS = 520

    def __init__(self, env, params=None):
        super().__init__(env, params)
        self.name = env.observer.held
        if not self.name:
            raise AssistError('夹爪里没有物品，无法放置')
        self.grip = 1.
        hand = self.hand_world()
        self.start_z = float(hand[2]) + float(self.params.get('approach_lift', 0.))
        self.counter = 0
        self.supported = 0
        self.detail.update(object=self.name)
        variant = {k: self.params[k] for k in VARIANT_KEYS if k in self.params}
        if variant:
            self.detail['variant'] = variant
        # Optional horizontal alignment above a target before lowering.
        align = self.params.get('align')
        self.target = None
        hand_target = None
        if align == 'home':
            hand_target, placement = home_hand_target(env, self.name)
            if self.params.get('spot') == 'centre':
                offset = np.asarray(env.states[self.name]['pos'], float)[:2] - hand[:2]
                hand_target = np.asarray(home_point(env, self.name), float)[:2] - offset
                placement = dict(placement, spot='centre')
            self.target = hand_target + (np.asarray(env.states[self.name]['pos'], float)[:2] - hand[:2])
            self.detail.update(placement=placement)
        elif align == 'stage':
            stage, source = stage_target(env, self.name)
            if stage is None:
                raise AssistError('当前没有暂存落点；请手动对准后直接轻放')
            self.target = stage
            self.detail['stage_source'] = source
        elif align is not None:
            self.target = np.asarray(align, float)[:2]
        if self.target is not None:
            offset = np.asarray(env.states[self.name]['pos'], float)[:2] - hand[:2]
            self.hand_target = hand_target if hand_target is not None else self.target - offset
            distance = float(np.linalg.norm(self.hand_target - hand[:2]))
            shifting = self.start_shift('align', toward_xy=self.hand_target)
            reach = float(np.linalg.norm(self.hand_target - self.shift_base_goal()))
            if reach > float(self.params.get('max_reach', MAX_REACH)):
                raise AssistError('底盘离落点 %.2f 米，超过手臂的舒适范围；请再靠近一些' % reach)
            self.detail.update(target=self.target.tolist(), align_distance_m=distance)
            if not shifting:
                self.enter('align')
        elif not self.start_shift('descend'):
            self.enter('descend')

    def _step(self):
        if self.phase == 'shift':
            if self.env.observer.held != self.name:
                return self.finish('dropped', phase='shift')
            request = self.shift_step()
            if request is not None:
                return request
        hand = self.hand_world()
        state = self.env.states[self.name]
        if self.phase == 'align':
            if self.env.observer.held != self.name:
                return self.finish('dropped', phase='align')
            delta, remaining = self.arm_toward([self.hand_target[0], self.hand_target[1], self.start_z])
            if np.linalg.norm(hand[:2] - self.hand_target) < .01:
                self.enter('descend')
            elif self.stalled(remaining, 25, .004):
                if self.start_creep('align'):
                    return self._step()
                return self.finish('blocked', phase='align', remaining_m=remaining)
            else:
                return self.request(arm=delta)
        if self.phase == 'creep':
            if self.env.observer.held != self.name:
                return self.finish('dropped', phase='creep')
            request = self.creep(self.hand_target)
            if request is not None:
                return request
            return self._step()
        if self.phase == 'descend':
            if self.env.observer.held != self.name:
                self.grip = -1.
                self.enter('withdraw')
                self.lift_to = hand[2] + .10
            else:
                self.supported = self.supported + 1 if state.get('supported') else 0
                dropped = self.start_z - hand[2]
                limit = float(self.params.get('max_descent', .6))
                delta, _ = self.arm_toward([hand[0], hand[1], hand[2] - .05], ARM_SLOW)
                if self.supported >= 2 or dropped > limit or self.stalled(hand[2], 18, .0015):
                    self.detail.update(release_height_drop_m=dropped, supported=self.supported >= 2)
                    self.grip = -1.
                    self.counter = 0
                    self.enter('open')
                else:
                    return self.request(arm=delta)
        if self.phase == 'open':
            self.counter += 1
            if self.counter > 14 and (state.get('released') or self.counter > int(self.params.get('open_steps', 40))):
                self.lift_to = hand[2] + float(self.params.get('withdraw', .10))
                self.enter('withdraw')
            return self.request()
        if self.phase == 'withdraw':
            delta, remaining = self.arm_toward([hand[0], hand[1], self.lift_to], ARM_SLOW * 2)
            if remaining < .01 or self.stalled(remaining, 20, .004):
                self.counter = 0
                self.enter('settle')
                return self._step()
            return self.request(arm=delta)
        if self.phase == 'settle':
            # Wait for the released object to settle.
            state = self.env.states[self.name]
            self.counter += 1
            settled = state.get('stable') is True and state.get('home') is not None
            if not state.get('released') or settled or self.counter > SETTLE_STEPS:
                return self.finish('released' if state.get('released') else 'still_held',
                                   home=state.get('home'), stable=state.get('stable'), settle_steps=self.counter)
            return self.request()
        return self.finish('released')


SWEEP_RADIUS = .15      # m from the hand's way back within which a standing object counts (both half-widths)
SWEEP_MARGIN = .03      # m of the held object's bottom over the tallest of them


def held_sweep_clearance(env, held, hand, rest):
    """Hand height at which the held object's bottom passes SWEEP_MARGIN over every other object standing near the
    straight way from the hand back to the travel pose; None when nothing is held or nothing stands there."""
    if not held:
        return None
    try:
        centre = np.asarray(env.ctrl.obj_pos(held + '_main'), float)
        low, _ = env.ctrl._obj_z_range(held + '_main')
    except Exception:
        return None
    below = float(hand[2] - (centre[2] + low))
    a, b = np.asarray(hand[:2], float), np.asarray(rest[:2], float)
    ab = b - a
    length = float(ab @ ab)
    top = None
    for name in (getattr(env, 'states', None) or {}):
        if name == held:
            continue
        try:
            p = np.asarray(env.ctrl.obj_pos(name + '_main'), float)
            _, high = env.ctrl._obj_z_range(name + '_main')
        except Exception:
            continue
        t = 0. if length < 1e-9 else float(np.clip((p[:2] - a) @ ab / length, 0., 1.))
        if float(np.linalg.norm(p[:2] - (a + t * ab))) < SWEEP_RADIUS:
            top = max(top if top is not None else -1e9, float(p[2] + high))
    return None if top is None else top + below + SWEEP_MARGIN


class TuckAssist(Assist):
    """Raise and retract the arm to its travel pose before moving the base."""
    kind = 'tuck'
    MAX_STEPS = 900

    def __init__(self, env, params=None):
        super().__init__(env, params)
        self.held = env.observer.held
        self.enter('lift')

    def _step(self):
        if self.held and self.env.observer.held != self.held:
            return self.finish('dropped', phase=self.phase, object=self.held)
        request = self._tuck('done')
        if request is not None:
            return request
        # Remember where this tuck ended: a pose short of the target (arm at
        # its limit) is not offered again until the arm or the grip changes.
        self.env._tucked = dict(held=self.held or '', hand=hand_local(self.env))
        return self.finish('tucked')


class MoveAssist(Assist):
    """Execute operator-specified fine motion.

    params (all optional, done in this order): grip_first 'open'|'close'; base_by [forward, left] m (base
    frame) or base_to [x, y] (world); turn_by_deg or face [x, y]; torso_by / torso_to m; hand_by
    [dx, dy, dz]
    m (frame 'base' default, or 'world') or hand_to [x, y, z] (world); wrist_by_deg or
    wrist_to_deg (finger
    closing direction, world); grip 'open'|'close' at the end. Ends 'moved', or 'blocked' with
    the phase that
    stopped making progress. Steps are recorded as the operator's own (source 'agent' for an agent).
    """
    kind = 'move'
    MAX_STEPS = 1200
    PHASES = ('grip_first', 'base', 'turn', 'torso', 'hand', 'wrist', 'grip')

    def __init__(self, env, params=None):
        super().__init__(env, params)
        p = self.params
        position, yaw = self.base_pose()
        c, s = math.cos(yaw), math.sin(yaw)
        self.base_goal = None
        if p.get('base_to') is not None:
            self.base_goal = np.asarray(p['base_to'], float)[:2]
        elif p.get('base_by') is not None:
            f, l = (float(v) for v in np.asarray(p['base_by'], float)[:2])
            self.base_goal = position + np.array([c * f - s * l, s * f + c * l])
        if self.base_goal is not None and float(np.linalg.norm(self.base_goal - position)) > 1.5:
            raise AssistError('一次精细移动底盘不超过 1.5 米；远处请用导航')
        self.yaw_goal = None
        if p.get('face') is not None:
            target = np.asarray(p['face'], float)[:2]
            origin = self.base_goal if self.base_goal is not None else position
            self.yaw_goal = math.atan2(target[1] - origin[1], target[0] - origin[0])
        elif p.get('turn_by_deg') is not None:
            self.yaw_goal = yaw + math.radians(float(p['turn_by_deg']))
        self.torso_goal = None
        try:
            model = env.env.sim.model
            self._torso_adr = int(model.jnt_qposadr[model.joint_name2id('mobilebase0_joint_torso_height')])
        except Exception:
            self._torso_adr = None
        if self._torso_adr is not None:
            now = float(env.env.sim.data.qpos[self._torso_adr])
            if p.get('torso_to') is not None:
                self.torso_goal = float(p['torso_to'])
            elif p.get('torso_by') is not None:
                self.torso_goal = now + float(p['torso_by'])
        self.hand_goal, self.hand_frame = None, p.get('frame', 'base')
        if p.get('hand_to') is not None:
            self.hand_goal = np.asarray(p['hand_to'], float)[:3]
        elif p.get('hand_by') is not None:
            delta = np.asarray(p['hand_by'], float)[:3]
            if self.hand_frame != 'world':
                delta = np.array([c * delta[0] - s * delta[1], s * delta[0] + c * delta[1], delta[2]])
            self.hand_goal = self.hand_world() + delta
        if self.hand_goal is not None and self.reach(self.hand_goal) > MAX_REACH + .06:
            raise AssistError('目标手位置离底盘 %.2f 米，超出手臂范围' % self.reach(self.hand_goal))
        self.wrist_goal = None
        if p.get('wrist_to_deg') is not None:
            self.wrist_goal = math.radians(float(p['wrist_to_deg']))
        elif p.get('wrist_by_deg') is not None:
            self.wrist_goal = self.finger_axis_angle() + math.radians(float(p['wrist_by_deg']))
        for key in ('grip_first', 'grip'):
            if p.get(key) not in (None, 'open', 'close'):
                raise AssistError('grip 只能是 open 或 close')
        self.counter = 0
        self.detail.update(goals=dict(base=_list(self.base_goal), yaw_deg=None if self.yaw_goal is None else
                                      round(math.degrees(self.yaw_goal), 1), torso=self.torso_goal,
                                      hand=_list(self.hand_goal), wrist_deg=None if self.wrist_goal is None else
                                      round(math.degrees(self.wrist_goal), 1), grip=p.get('grip')))
        self._advance(0)

    def _advance(self, index):
        for phase in self.PHASES[index:]:
            if self._wanted(phase):
                self.enter(phase)
                self.counter = 0
                return
        self.enter('done')

    def _wanted(self, phase):
        p = self.params
        return dict(grip_first=p.get('grip_first') is not None, base=self.base_goal is not None,
                    turn=self.yaw_goal is not None, torso=self.torso_goal is not None,
                    hand=self.hand_goal is not None, wrist=self.wrist_goal is not None,
                    grip=p.get('grip') is not None)[phase]

    def _next(self):
        self._advance(self.PHASES.index(self.phase) + 1)
        return self._step()

    def _blocked(self, **detail):
        return self.finish('blocked', phase=self.phase, **detail)

    def _step(self):
        if self.phase in ('grip_first', 'grip'):
            self.grip = 1. if self.params.get(self.phase) == 'close' else -1.
            self.counter += 1
            if self.counter > 24:
                return self._next()
            return self.request()
        if self.phase == 'base':
            position, yaw = self.base_pose()
            offset = self.base_goal - position
            distance = float(np.linalg.norm(offset))
            if distance < .01:
                if self.stopping():
                    return self.drive(np.zeros(2), 0.)
                return self._next()
            if self.stalled(distance, 25, .003):
                return self._blocked(remaining_m=round(distance, 3))
            c, s = math.cos(yaw), math.sin(yaw)
            local = np.array([c * offset[0] + s * offset[1], -s * offset[0] + c * offset[1]])
            return self.drive(local / max(distance, 1e-9) * min(.15, 2. * distance + .02), 0., speed=.15)
        if self.phase == 'turn':
            _, yaw = self.base_pose()
            error = _wrap(self.yaw_goal - yaw)
            if abs(error) < .02:
                if self.stopping():
                    return self.drive(np.zeros(2), 0.)
                return self._next()
            if self.stalled(abs(error), 30, .01):
                return self._blocked(remaining_deg=round(math.degrees(error), 1))
            return self.drive(np.zeros(2), float(np.clip(1.6 * error, -.3, .3)), yaw_rate=.3)
        if self.phase == 'torso':
            now = float(self.env.env.sim.data.qpos[self._torso_adr])
            error = self.torso_goal - now
            if abs(error) < .005:
                return self._next()
            if self.stalled(abs(error), 30, .002):
                return self._blocked(remaining_m=round(error, 3))
            return self.request(torso=float(np.clip(error / .02, -1., 1.)))
        if self.phase == 'hand':
            delta, remaining = self.arm_toward(self.hand_goal, ARM_SLOW * 1.5)
            if remaining < .006:
                return self._next()
            if self.stalled(remaining, 25, .003):
                return self._blocked(remaining_m=round(remaining, 3))
            return self.request(arm=delta)
        if self.phase == 'wrist':
            error = _wrap(self.wrist_goal - self.finger_axis_angle())
            if abs(error) > math.pi / 2:
                error -= math.copysign(math.pi, error)       # the same finger axis, turned the short way
            error = self.wrist_turn(error)
            if abs(error) < .03:
                return self._next()
            if self.stalled(abs(error), 25, .01):
                return self._blocked(remaining_deg=round(math.degrees(error), 1))
            return self.request(wrist=float(np.clip(1.5 * error, -.25, .25)))
        hand = self.hand_world()
        position, yaw = self.base_pose()
        return self.finish('moved', hand=hand.round(4).tolist(), base=position.round(4).tolist(),
                           yaw_deg=round(math.degrees(yaw), 1))


def _list(value):
    return None if value is None else [round(float(v), 4) for v in np.asarray(value).ravel()]


def create(env, kind, params=None):
    """The PandaOmron assist of ``kind`` (the G1-D's: pamm.robots.g1d_assist.create, via the robot profile)."""
    if kind not in KINDS:
        raise AssistError('未知的托管类型')
    return dict(nav=NavAssist, grasp=GraspAssist, place=PlaceAssist, tuck=TuckAssist, move=MoveAssist)[kind](env, params)


RECOMMENDATIONS = dict(
    nav=dict(kind='nav', params={}, key='n', label='导航到站位'),
    grasp=dict(kind='grasp', params={}, key='b', label='抓取物品'),
    home=dict(kind='place', params={'align': 'home'}, key='h', label='放进归宿'),
    stage=dict(kind='place', params={'align': 'stage'}, key='j', label='放到暂存点'),
    tuck=dict(kind='tuck', params={}, key='u', label='收回行驶姿态'))


def recommend(env):
    """The one assist that fits the planner's current request and phase.

    Guided collection leaves little choice at each stage; the UI highlights
    this assist (Enter runs it) and asks for confirmation before any other.
    Returns None when nothing fits (unguided, finished, no request). PandaOmron only (see create)."""
    request = getattr(env, '_request', None)
    if request is None or getattr(env, '_terminated', False) or getattr(env, '_truncated', False):
        return None
    kind, name = request
    held = env.observer.held
    if kind == 'stage' and held in (None, name) and stage_target(env, name)[0] is None:
        return dict(name='replan', kind=None, params={}, key=None, label='跳过这次暂存',
                    reason='规划没有给出暂存落点，自动选点也找不到合适位置：跳过这次暂存，让规划器重新决定；也可以手动选一处放下',
                    object=name, replan=True)
    base = np.asarray(env.ctrl.obj_pos('mobilebase0_base'), float)[:2]
    stand = env.interaction_context().get('stand') if held in (None, name) else None
    at_stand = stand is not None and float(np.linalg.norm(np.asarray(stand, float)[:2] - base)) < .25
    if held and held != name:
        choice, reason = 'nav', '手里拿的不是当前物品：先送到它的归宿'
    elif held:
        # Same reach test as PlaceAssist (the hand over the drop point, not the
        # object), so a recommended placement is not rejected as out of reach.
        hand = np.asarray(env.env.sim.data.get_site_xpos(SITE), float)[:2]
        if kind == 'stage':
            target = stage_target(env, name)[0]
            offset = np.asarray(env.ctrl.obj_pos(name + '_main'), float)[:2] - hand
            hand_target = None if target is None else np.asarray(target, float)[:2] - offset
        else:
            hand_target = home_hand_target(env, name, strict=False)[0]
        distance = None if hand_target is None else float(np.linalg.norm(np.asarray(hand_target, float)[:2] - base))
        if distance is not None and distance <= float(MAX_REACH):
            choice, reason = ('stage', '已到暂存点前：放下') if kind == 'stage' else ('home', '已到归宿前：放进去')
        elif at_stand and distance is not None:
            choice = 'stage' if kind == 'stage' else 'home'
            row = dict(RECOMMENDATIONS[choice], name=choice, object=name,
                       reason='已在规划站位，但离落点约 %.2f 米：先慢慢靠近再放下' % distance)
            row['params'] = dict(row['params'], base_toward=round(distance - (MAX_REACH - CLOSE_IN_MARGIN), 3))
            return row
        else:
            choice, reason = 'nav', '已抓起：开到落点前'
    else:
        distance = float(np.linalg.norm(np.asarray(env.states[name]['pos'], float)[:2] - base))
        # Same limit the grasp assist enforces (base centre to object).
        if distance <= float(MAX_REACH):
            choice, reason = 'grasp', '已到物品前：抓起'
        elif at_stand:
            row = dict(RECOMMENDATIONS['grasp'], name='grasp', object=name,
                       reason='已在规划站位，但离物品约 %.2f 米：先慢慢靠近再抓' % distance)
            row['params'] = dict(row['params'], object=name,
                                 base_toward=round(distance - (MAX_REACH - CLOSE_IN_MARGIN), 3))
            return row
        else:
            choice, reason = 'nav', '开到当前物品前'
    if choice == 'nav' and not tucked(env):
        # Raise and pull in the arm first (its own step), then drive.
        choice, reason = 'tuck', '先收回行驶姿态（抬过台面、手臂收近车身），再导航：' + reason
    row = dict(RECOMMENDATIONS[choice], name=choice, reason=reason, object=name)
    if choice == 'grasp':
        row['params'] = dict(row['params'], object=name)
    return row
