"""G1-D grasp, placement and navigation assists. Each step produces a 13-component action. Grasp
and release planning checks joint travel and scene clearance on a separate MuJoCo state.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from . import g1d
from ..assist import AssistError                     # the session catches this class

SCHEMA = 'mm-assist/1'
KINDS = ('nav', 'grasp', 'place', 'tuck', 'move')
ROBOT_PREFIXES = ('robot0_', 'gripper0_', 'mobilebase0_')

APPROACH_TILT = 0.45                 # rad below horizontal (real operators ~25 deg)
WAISTS = (0.0, 0.26, 0.52)           # rad of waist pitch tried, smallest first (0.52 = the teleop limit)
HAND_DROPS = (0.24, 0.18, 0.30, 0.12, 0.36, 0.42)   # m, grasp centre below the shoulder (real median 0.24)
RELEASE_HEIGHTS = (0.012, 0.05, 0.10)  # m, held object's bottom over the drop surface (lowest first)
REACH_H = (0.26, 0.56)               # m, shoulder -> grasp centre, horizontal along the heading
REACH_OUT, REACH_IN = 0.25, 0.12     # m sideways from the shoulder: outward, and inward across the chest
LIFT_MAX = 2 * g1d.LIFT_RANGE_M
GRIP_MAX_WIDTH = 0.075               # m across the fingers (opening 85 mm)
FINGER_REACH = 0.035                 # m of a deep object between the fingers, from its near edge
SUPPORT_CLEAR = 0.02                 # m, grasp point above the support
TOP_CLEAR = 0.04                     # m, fingers above the object top before lowering
NEIGHBOUR_CLEAR = 0.08
HELD_RADIUS_MAX = 0.05               # m of a held object's footprint checked around its path to the home
FINGER_BOX_X, FINGER_BOX_Z = 0.014, (-0.024, 0.025)
OPEN_HALF = 0.0425                   # m, an open finger's inner face from the grip site (85 mm opening)
FINGER_PLATE_THICK = 0.012           # m of finger plate behind that face (rounded up)
FINGER_TIP_Z = (0.008, 0.018, 0.028)  # grip-site z of the plates' tip end (the approach, site +z, points to the tips)
FINGER_LAND_MARGIN = 0.004           # m kept free between an open finger and the object it comes down beside
LAND_TOL = 0.003                     # m the object may stand above a fingertip before the finger lands on it
DROP_CLEAR = 0.02                    # m kept free around a held object's outline where it is set down
NARROW_PREFERENCE = 3.0              # section choice: each cm narrower than 3 cm counts like 3 cm nearer the centre
STAGE_SHIFTS = (0.05, 0.10)          # m a staging spot moves when something already stands on it
NEIGHBOUR_RADIUS = 0.20              # m, objects this close to the hand path raise the approach height
CONTACT_TOL = 0.001                  # m of penetration counted as a collision in plan checks
PATH_TOL = 0.0                       # the same along an arm move: a finger grazing the counter top stops the hand
PATH_STEP_Q, PATH_STEP_M = 0.08, 0.03   # rad of the largest joint / m of the hand between checked poses of an arm move
IK_ITERS, IK_TOL_P, IK_TOL_R = 60, 0.006, 0.06
JOINT_MARGIN = 0.05                  # rad to a joint limit in a planned pose
ARM_SPEED, ARM_SLOW = 0.25, 0.08     # m/s of the hand target
ROT_SPEED = 0.8                      # rad/s
LIFT_FAST, LIFT_SLOW = 1.0, 0.5      # fraction of the 60 mm/s column speed
WAIST_RATE = 0.8                     # fraction of the 0.35 rad/s waist speed
V_MAX, W_MAX = 0.2, 0.5              # base m/s, rad/s (real teleop 0.2 / 0.6)
V_ACC, W_ACC = 0.25, 0.8             # m/s^2, rad/s^2
CARRY_V, CARRY_W, CARRY_V_ACC, CARRY_W_ACC = 0.15, 0.35, 0.15, 0.4
PINCH_W, PINCH_W_ACC = 0.18, 0.2
STEEP_TILTS = (1.25, 1.45, 1.05, 0.85, 0.7)   # rad below horizontal, steep grasps across a narrow section; the
#   shallower ones reach thin flat utensils (peelers) on a counter, which the arm cannot reach at 70-80 deg
ELONGATED = 2.5                      # long/narrow ratio from which the steep, centred grasp is tried first
LONG_OBJECT = 0.15                   # m, centre grasp threshold for elongated objects
LOOKAHEAD, TURN_IN_PLACE = 0.35, 0.45
ARRIVE_TOL, FACE_TOL = 0.06, 0.04
CREEP_SPEED = 0.08                   # m/s for the last straight metres to the stand
STAND_MARGIN = 0.03                  # m the robot must be clear of the furniture in front at the stand
PRESTAND_BACK = (0.40, 0.55, 0.30)   # m behind the stand where the route ends
STAND_DISTANCES = np.arange(0.36, 1.10, 0.02)
STAND_TURNS = tuple(sorted({round(sign * k * math.pi / 12, 4) for k in range(13) for sign in (1, -1)},
                           key=lambda t: (abs(t), t)))    # the whole circle, nearest the reference first
STAND_ANGLES = tuple(k * math.pi / 24 for k in range(48))
TRAVEL_HAND = np.array([0.30, -0.20, -0.05])   # torso frame, right arm (the PARKED pose)
TRAVEL_CLEAR_EMPTY, TRAVEL_CLEAR_HELD = 0.10, 0.06
DT = 1.0 / g1d.CONTROL_FREQ


def _wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _rotvec(R):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_rotvec()


def steep_frame(closing, away, tilt):
    """Grasp-site orientation (world) for a steep approach: the fingers close along the horizontal unit vector
    ``closing``; the approach is tilted ``tilt`` below horizontal toward ``away`` (horizontal, normal to
    ``closing``)."""
    y = np.r_[np.asarray(closing, float)[:2], 0.0]
    y /= max(np.linalg.norm(y), 1e-9)
    a = np.r_[np.asarray(away, float)[:2], 0.0]
    a = a - (a @ y) * y
    a /= max(np.linalg.norm(a), 1e-9)
    z = math.cos(tilt) * a + np.array([0, 0, -math.sin(tilt)])
    return np.column_stack([np.cross(y, z), y, z])


def narrow_section(pts, centre_xy, near_to=None, prefer_narrow=False):
    """For an object too wide across a forward grasp: the horizontal long axis u, the narrow axis n, and the
    section (2 cm bands along u, 1.5 cm ends skipped) closest to the centre whose width across n fits the
    fingers -- or, with ``near_to``, the fitting section closest to that point (a shorter reach).
    Returns (u, n, grasp xy, width) or None."""
    xy = pts[:, :2] - centre_xy
    vals, vecs = np.linalg.eigh(xy.T @ xy / max(len(xy), 1))
    u, n = vecs[:, 1], vecs[:, 0]
    along, across = xy @ u, xy @ n
    lo, hi = along.min() + 0.015, along.max() - 0.015
    best = None
    for start in np.arange(lo, max(lo, hi - 0.02) + 1e-9, 0.01):
        band = (along >= start) & (along < start + 0.02)
        if band.sum() < 12:
            continue
        width = float(np.ptp(across[band]))
        if width > GRIP_MAX_WIDTH:
            continue
        mid = start + 0.01
        if near_to is not None:
            key = float(np.linalg.norm(np.asarray(centre_xy, float) + mid * u - np.asarray(near_to, float)[:2]))
        else:
            key = abs(mid)
            if prefer_narrow:
                key += NARROW_PREFERENCE * max(0.0, width - 0.03)
        if best is None or key < best[3]:
            best = (mid, 0.5 * float(across[band].min() + across[band].max()), width, key)
    if best is None:
        return None
    mid, cross, width, _ = best
    return u, n, np.asarray(centre_xy, float) + mid * u + cross * n, width


def approach_frame(phi, tilt=APPROACH_TILT):
    """Grasp-site orientation (world): approach (site z) at azimuth phi, tilted down; the fingers close along
    site y, kept horizontal; site x points down (the wrist camera bracket on top)."""
    z = np.array([math.cos(tilt) * math.cos(phi), math.cos(tilt) * math.sin(phi), -math.sin(tilt)])
    y = np.array([-math.sin(phi), math.cos(phi), 0.0])
    return np.column_stack([np.cross(y, z), y, z])


# --------------------------------------------------------------------------- robot view
class Robot:
    """Read the robot state and plan with a dedicated MjData."""

    def __init__(self, env):
        self.env = env
        self.sim = env.env.sim
        self.m, self.d = self.sim.model._model, self.sim.data._data
        self.st = env.env._active_arm
        self.st.ensure_bound()
        self.side = self.st.side
        robot = env.env.robots[0]
        self.lift_adr = [self.m.joint(j).qposadr[0] for j in robot.robot_model.torso_joints]
        self.waist_adr = self.m.joint('robot0_waist_pitch_joint').qposadr[0]
        self.site = self.st.arm[self.side]['site']
        self.shoulder_body = self.m.body(f'robot0_{self.side}_shoulder_pitch_link').id
        self.base_body = self.m.body('mobilebase0_base').id
        self.finger_adr = [self.m.joint(f'gripper0_{self.side}_Joint{k}_1').qposadr[0] for k in (1, 2)]
        self.plan = mujoco.MjData(self.m)
        names = [self.m.body(i).name for i in range(self.m.nbody)]
        self.body_names = names
        self.robot_body = np.array([n.startswith(ROBOT_PREFIXES) for n in names])
        self.arm_body = np.array([n.startswith((f'robot0_{self.side}_', f'gripper0_{self.side}_')) for n in names])

    def refresh(self):
        self.st.ensure_bound()
        if self.st.side != self.side:
            self.__init__(self.env)
        return self

    # live state
    def base(self):
        R = self.d.xmat[self.base_body].reshape(3, 3)
        return self.d.xpos[self.base_body][:2].copy(), float(math.atan2(R[1, 0], R[0, 0]))

    def torso(self, d=None):
        d = self.d if d is None else d
        return d.xmat[self.st.torso].reshape(3, 3).copy(), d.xpos[self.st.torso].copy()

    def hand(self):
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def hand_torso(self):
        p, R = self.hand()
        Rt, pt = self.torso()
        return Rt.T @ (p - pt), Rt.T @ R

    def target(self):
        p, R = self.st.target[self.side]
        return np.asarray(p, float).copy(), np.asarray(R, float).copy()

    def lift(self):
        return float(sum(self.d.qpos[a] for a in self.lift_adr))

    def lift_target(self):
        return float(np.sum(self.st.lift_target))

    def waist(self):
        return float(self.d.qpos[self.waist_adr])

    def waist_target(self):
        return float(self.st.waist_target)

    def arm_q(self):
        return self.d.qpos[self.st.arm[self.side]['qadr']].copy()

    def gap(self):
        q = np.mean([self.d.qpos[a] for a in self.finger_adr])
        return float(g1d.gripper_gap_m(q))

    def shoulder_y(self):
        return 0.10 if self.side == 'left' else -0.10

    def lateral_ok(self, rel_y):
        """Sideways offset from the shoulder (base frame, +left) within the arm's comfortable range."""
        inward = rel_y if self.side == 'right' else -rel_y
        return -REACH_OUT <= inward <= REACH_IN

    # plans
    def plan_pose(self, lift=None, q=None, open_fingers=False, waist=None, base=None):
        pd = self.plan
        pd.qpos[:] = self.d.qpos
        if lift is not None:
            for a in self.lift_adr:
                pd.qpos[a] = lift / len(self.lift_adr)
        if waist is not None:
            pd.qpos[self.waist_adr] = waist
        if q is not None:
            pd.qpos[self.st.arm[self.side]['qadr']] = q
        if open_fingers:
            for a in self.finger_adr:
                pd.qpos[a] = g1d.GRIPPER_Q_OPEN
        if base is not None:
            from .g1d_scene import place_base
            place_base(self.m, pd, np.asarray(base[0], float), float(base[1]))
        else:
            mujoco.mj_kinematics(self.m, pd)
        return pd

    def fk_torso(self, q, lift=None, waist=None):
        """Grasp-site pose in the torso frame for arm joints q (live lift and waist unless given)."""
        pd = self.plan_pose(lift, q, waist=waist)
        Rt, pt = self.torso(pd)
        return Rt.T @ (pd.site_xpos[self.site] - pt), Rt.T @ pd.site_xmat[self.site].reshape(3, 3)

    def torso_at(self, lift, waist, base=None):
        return self.torso(self.plan_pose(lift, waist=waist, base=base))

    def shoulder_at(self, lift, waist, base=None):
        pd = self.plan_pose(lift, waist=waist, base=base)
        return pd.xpos[self.shoulder_body].copy()

    def ik(self, lift, waist, p_T, R_T, q0=None, seeds=True):
        """Joint solution for the grasp site at (p_T, R_T) in the torso frame at the given lift and waist, best of
        a few starting postures (current / given, the IK rest posture, a reaching-down one).
        Returns (q, position error m, rotation error rad, min joint margin rad)."""
        first = self._ik_once(lift, waist, p_T, R_T, q0)
        if not seeds or (first[1] < IK_TOL_P and first[2] < IK_TOL_R):
            return first
        a = self.st.arm[self.side]
        best = first
        for seed in (a['rest'], np.clip(a['rest'] + np.array([-0.5, 0, 0, 0.4, 0, 0.6, 0]) * np.array(
                [1, 1, 1, 1, 1, 1, 1]), a['lo'], a['hi'])):
            cand = self._ik_once(lift, waist, p_T, R_T, seed)
            if cand[1] + 0.3 * cand[2] < best[1] + 0.3 * best[2]:
                best = cand
        return best

    def _ik_once(self, lift, waist, p_T, R_T, q0=None):
        a, m = self.st.arm[self.side], self.m
        pd = self.plan_pose(lift, waist=waist)
        Rt, pt = self.torso(pd)
        p_w, R_w = pt + Rt @ p_T, Rt @ R_T
        q = np.array(self.arm_q() if q0 is None else q0, float)
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        e_p, e_r = np.zeros(3), np.zeros(3)
        for _ in range(IK_ITERS):
            pd.qpos[a['qadr']] = q
            mujoco.mj_kinematics(m, pd)
            mujoco.mj_comPos(m, pd)
            e_p = p_w - pd.site_xpos[a['site']]
            e_r = _rotvec(R_w @ pd.site_xmat[a['site']].reshape(3, 3).T)
            if np.linalg.norm(e_p) < 2e-4 and np.linalg.norm(e_r) < 2e-3:
                break
            mujoco.mj_jacSite(m, pd, jacp, jacr, a['site'])
            J = np.vstack([jacp[:, a['dof']], g1d.IK_ROT_WEIGHT * jacr[:, a['dof']]])
            e = np.concatenate([e_p, g1d.IK_ROT_WEIGHT * e_r])
            J_pinv = J.T @ np.linalg.inv(J @ J.T + g1d.IK_DAMPING ** 2 * np.eye(6))
            dq = J_pinv @ e + (np.eye(7) - J_pinv @ J) @ (g1d.IK_REST_GAIN * (a['rest'] - q))
            dq *= min(1.0, g1d.IK_STEP_MAX / max(1e-9, np.abs(dq).max()))
            q = np.clip(q + dq, a['lo'], a['hi'])
        lo, hi = a['lo'] - g1d.JOINT_MARGIN, a['hi'] + g1d.JOINT_MARGIN
        margin = float(min(np.min(q - lo), np.min(hi - q)))
        return q, float(np.linalg.norm(e_p)), float(np.linalg.norm(e_r)), margin

    def _scene_contacts(self, pd, mask, ignore=(), self_contacts=False, tol=CONTACT_TOL):
        mujoco.mj_fwdPosition(self.m, pd)
        out = []
        for c in pd.contact[:pd.ncon]:
            depth = -float(c.dist)
            if depth <= 0 or depth < min(tol, CONTACT_TOL):
                continue
            b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            for mine, other in ((b1, b2), (b2, b1)):
                if not mask[mine]:
                    continue
                if not self.robot_body[other]:
                    name = self.body_names[other]
                    if depth >= tol and not name.startswith(tuple(ignore)):
                        out.append((name, round(depth, 4)))
                elif self_contacts and not mask[other] and depth >= CONTACT_TOL:
                    # the arm against the robot's own torso / head / other arm / base (v5 assets collide)
                    out.append(('self:' + self.body_names[other], round(depth, 4)))
        return out

    def contacts(self, lift, q, ignore=(), open_fingers=False, waist=None, tol=CONTACT_TOL):
        """Active arm/gripper contacts with the scene (not the robot, not the ``ignore`` prefixes)."""
        return self._scene_contacts(self.plan_pose(lift, q, open_fingers, waist), self.arm_body, ignore, True, tol)

    def body_contacts(self, base, lift=None, waist=None, q=None):
        """Any robot part's contacts with the scene with the base at ``base`` = (xy, yaw)."""
        return self._scene_contacts(self.plan_pose(lift, q, False, waist, base), self.robot_body)


def get_robot(env):
    """One Robot view per environment and model (its private MjData is large)."""
    cached = getattr(env, '_g1d_assist_robot', None)
    if cached is None or cached.m is not env.env.sim.model._model:
        cached = Robot(env)
        env._g1d_assist_robot = cached
    return cached.refresh()


def object_points(env, name):
    from ..tray_geometry import collision_points
    return np.asarray(collision_points(env.env, name), float)


def surfaces_top(env):
    """Highest support surface of the scene objects (start surfaces stay in, as in assist.travel_pose)."""
    supports = [s.get('support_z') for s in env.states.values() if s.get('support_z') is not None]
    work = getattr(env, 'work_surface_z', None)
    supports += [work] if work is not None else []
    return max(supports) if supports else 0.92


ROBOT_PREFIXES = ('robot0_', 'gripper0_', 'mobilebase0_')


_GEOMS_OF = {}


def _geoms_of(m, prefixes):
    """Geom ids of the bodies whose name starts with one of ``prefixes`` (cached per model)."""
    key = (id(m), m.ngeom, m.nbody, prefixes)
    ids = _GEOMS_OF.get(key)
    if ids is None:
        names = [m.body(i).name for i in range(m.nbody)]
        ids = np.array([g for g in range(m.ngeom) if names[int(m.geom_bodyid[g])].startswith(prefixes)], int)
        _GEOMS_OF[key] = ids
    return ids


def surface_under(env, points_xy, skip=(), z_from=2.5):
    """Cast downward rays from z_from and return the highest scene surface under each XY point,
    excluding the robot and specified bodies.
    """
    m, d = env.env.sim.model._model, env.env.sim.data._data
    ids = _geoms_of(m, ROBOT_PREFIXES + tuple(skip))
    saved = m.geom_group[ids].copy()
    down, top = np.array([0.0, 0.0, -1.0]), -np.inf
    groups = np.array([1, 1, 1, 1, 1, 0], np.uint8)
    geom = np.zeros(1, np.int32)
    try:
        m.geom_group[ids] = 5
        for x, y in points_xy:
            dist = mujoco.mj_ray(m, d, np.array([float(x), float(y), float(z_from)]), down, groups, 1, -1, geom)
            if dist >= 0:
                top = max(top, float(z_from) - float(dist))
    finally:
        m.geom_group[ids] = saved
    return top


def closing_width(env, name, point, R_world, nx=7, nz=7):
    """Gap the fingers close to on ``name`` with the grip site at ``point`` / ``R_world``: rays from both sides
    along the closing axis (site y) over the finger plates (FINGER_BOX_X / FINGER_BOX_Z), seeing only that object;
    None when no ray hits it (the fingers would close on air)."""
    m, d = env.env.sim.model._model, env.env.sim.data._data
    ids = _geoms_of(m, (name + '_',))
    saved = m.geom_group[ids].copy()
    R = np.asarray(R_world, float)
    y_axis = R[:, 1]
    only = np.array([0, 0, 0, 0, 0, 1], np.uint8)
    geom = np.zeros(1, np.int32)
    plus, minus = [], []
    try:
        m.geom_group[ids] = 5
        for x in np.linspace(-FINGER_BOX_X, FINGER_BOX_X, nx):
            for z in np.linspace(FINGER_BOX_Z[0], FINGER_BOX_Z[1], nz):
                base = np.asarray(point, float) + R[:, 0] * x + R[:, 2] * z
                dist = mujoco.mj_ray(m, d, base + 0.06 * y_axis, -y_axis, only, 1, -1, geom)
                if 0 <= dist <= 0.12:
                    plus.append(0.06 - float(dist))
                dist = mujoco.mj_ray(m, d, base - 0.06 * y_axis, y_axis, only, 1, -1, geom)
                if 0 <= dist <= 0.12:
                    minus.append(-0.06 + float(dist))
    finally:
        m.geom_group[ids] = saved
    if not plus or not minus:
        return None
    return max(plus) - min(minus)


def finger_landing(env, name, point, R_world, rise, nx=4, ny=4):
    """Return the object's height above the descending finger plates in metres. Positive values
    indicate interference and -inf indicates clearance.
    """
    m, d = env.env.sim.model._model, env.env.sim.data._data
    ids = _geoms_of(m, (name + '_',))
    saved = m.geom_group[ids].copy()
    R, point = np.asarray(R_world, float), np.asarray(point, float)
    z0 = float(point[2] + rise + 0.05)
    down = np.array([0.0, 0.0, -1.0])
    only = np.array([0, 0, 0, 0, 0, 1], np.uint8)
    geom = np.zeros(1, np.int32)
    worst = -np.inf
    try:
        m.geom_group[ids] = 5
        for side in (1.0, -1.0):
            for x in np.linspace(-FINGER_BOX_X, FINGER_BOX_X, nx):
                for y in np.linspace(OPEN_HALF - FINGER_LAND_MARGIN, OPEN_HALF + FINGER_PLATE_THICK, ny):
                    for z in FINGER_TIP_Z:
                        p = point + R[:, 0] * x + R[:, 1] * (side * y) + R[:, 2] * z
                        dist = mujoco.mj_ray(m, d, np.array([p[0], p[1], z0]), down, only, 1, -1, geom)
                        if dist >= 0:
                            worst = max(worst, z0 - float(dist) - float(p[2]))
    finally:
        m.geom_group[ids] = saved
    return worst


def held_footprint(env, name, margin=DROP_CLEAR):
    """Points (xy relative to the object's centre) covering a held object's outline grown by ``margin``."""
    from scipy.spatial import ConvexHull
    centre = np.asarray(env.ctrl.obj_pos(name + '_main'), float)[:2]
    rel = object_points(env, name)[:, :2] - centre
    if len(rel) < 3:
        return np.zeros((1, 2))
    try:
        hull = rel[ConvexHull(rel).vertices]
    except Exception:                                   # degenerate (a flat object seen edge-on)
        return rel
    mid = hull.mean(0)
    out = hull - mid
    grown = hull + margin * out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
    edges = [(a + b) / 2 for a, b in zip(grown, np.roll(grown, -1, axis=0))]
    lo, hi = grown.min(0), grown.max(0)
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 6), np.linspace(lo[1], hi[1], 6))
    grid = np.c_[gx.ravel(), gy.ravel()]
    a, b = grown, np.roll(grown, -1, axis=0)                 # counter-clockwise hull
    inside = np.all((b[:, 0] - a[:, 0])[None] * (grid[:, 1:2] - a[None, :, 1])
                    - (b[:, 1] - a[:, 1])[None] * (grid[:, 0:1] - a[None, :, 0]) >= -1e-9, axis=1)
    return np.vstack([grown, edges, grid[inside]])


def drop_blocked(env, name, obj_xy, footprint, z_from):
    """Return the height of obstructions in the enlarged placement footprint relative to the
    support, together with the support height.
    """
    tidy = tuple(n + '_' for n in getattr(env, 'states', {}))
    obj_xy = np.asarray(obj_xy, float)[:2]
    floor = surface_under(env, [obj_xy], skip=tidy, z_from=z_from)
    top = surface_under(env, obj_xy + np.asarray(footprint, float), skip=(name + '_',), z_from=z_from)
    return float(top - floor) if np.isfinite(floor) and np.isfinite(top) else 0.0, floor


def path_ground(env, name, a_xy, b_xy, radius, z_from):
    """Compute the highest surface below the hand along the carry path."""
    a, b = np.asarray(a_xy, float)[:2], np.asarray(b_xy, float)[:2]
    n = max(2, int(math.ceil(float(np.linalg.norm(b - a)) / 0.03)) + 1)
    pts = [a + radius * np.array(v) for v in ((1, 0), (-1, 0), (0, 1), (0, -1))]
    pts += [a + (b - a) * k / (n - 1) for k in range(n)]
    return surface_under(env, pts, skip=(name + '_',), z_from=z_from)


def neighbour_top(env, a_xy, b_xy, skip=()):
    """Highest object top within NEIGHBOUR_RADIUS of the segment a-b (xy); -inf if none."""
    a, b = np.asarray(a_xy, float)[:2], np.asarray(b_xy, float)[:2]
    ab = b - a
    top = -np.inf
    for name in env.states:
        if name in skip:
            continue
        p = np.asarray(env.ctrl.obj_pos(name + '_main'), float)
        t = float(np.clip((p[:2] - a) @ ab / max(ab @ ab, 1e-9), 0, 1))
        if np.linalg.norm(p[:2] - (a + t * ab)) < NEIGHBOUR_RADIUS:
            _, high = env.ctrl._obj_z_range(name + '_main')
            top = max(top, float(p[2] + high))
    return top


def _shoulder_offsets(robot):
    """Shoulder in the base frame for each waist pitch, lift 0 (the lift only adds height)."""
    cache = getattr(robot, '_shoulder_offsets', None)
    if cache is None:
        cache = {}
        for w in WAISTS:
            pd = robot.plan_pose(0.0, waist=w)
            R = pd.xmat[robot.base_body].reshape(3, 3)
            cache[w] = R.T @ (pd.xpos[robot.shoulder_body] - pd.xpos[robot.base_body])
        robot._shoulder_offsets = cache
    return cache


def reach_possible(robot, base_xy, base_yaw, point):
    """Cheap test (no IK): from this base pose, with some waist pitch and lift height, is ``point`` (world)
    within the hand's comfortable range?  Returns the smallest such waist pitch or None."""
    c, s = math.cos(base_yaw), math.sin(base_yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    base_z = float(robot.d.xpos[robot.base_body][2])
    rel_point = R.T @ (np.asarray(point, float) - np.r_[base_xy, base_z])
    for w, off in _shoulder_offsets(robot).items():
        rel = rel_point - off
        drop_lo, drop_hi = -rel[2], -rel[2] + LIFT_MAX      # hand below the shoulder, lift at 0 .. at the top
        if REACH_H[0] <= rel[0] <= REACH_H[1] and robot.lateral_ok(rel[1]) and drop_hi >= 0.05 and drop_lo <= 0.42:
            return w
    return None


# --------------------------------------------------------------------------- grasp / release plans
def _vertical_plan(robot, point, R_world, delta, ignore=(), open_fingers=False, check_path=True,
                   tol_p=IK_TOL_P, tol_r=IK_TOL_R, lift_min=0.0):
    """Waist pitch, arm pose and lift heights that put the grasp site at ``point`` (world, orientation R_world)
    after lowering the lift by ``delta`` from a pose ``delta`` higher.  Returns (plan, None) or (None, reason)."""
    reasons = []
    current_w = float(np.clip(robot.waist(), 0.0, g1d.WAIST_PITCH_MAX))
    waists = sorted(set(WAISTS) | {round(current_w, 3)}, key=lambda w: (abs(w - current_w) > 0.02, w))
    base_xy, base_yaw = robot.base()
    lift_now = robot.lift()
    for w in waists:
        if reach_possible(robot, base_xy, base_yaw, point) is None:
            reasons.append('out of reach')
            break
        sh0 = robot.shoulder_at(0.0, w)
        tried = set()
        for drop in HAND_DROPS:
            lift_low = float(np.clip(point[2] + drop - sh0[2], 0.0, LIFT_MAX - delta))
            if round(lift_low, 3) in tried:
                continue
            tried.add(round(lift_low, 3))
            lift_high = lift_low + delta
            Rt, pt = robot.torso_at(lift_low, w)
            sh = robot.shoulder_at(lift_low, w)
            c, s = math.cos(base_yaw), math.sin(base_yaw)
            rel = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]]) @ (np.asarray(point, float) - sh)
            if not (REACH_H[0] <= rel[0] <= REACH_H[1]) or not robot.lateral_ok(rel[1]):
                reasons.append('waist %.2f: hand %.2f m ahead / %.2f m beside the shoulder' % (w, rel[0], rel[1]))
                break                                     # the drop does not change the horizontal reach
            p_T, R_T = Rt.T @ (np.asarray(point, float) - pt), Rt.T @ R_world
            q, ep, er, margin = robot.ik(lift_low, w, p_T, R_T)
            if ep > tol_p or er > tol_r:
                reasons.append('IK error %.3f m / %.2f rad' % (ep, er))
                continue
            if margin < JOINT_MARGIN:
                reasons.append('joint limit (%.2f rad)' % margin)
                continue
            hits = robot.contacts(lift_low, q, ignore, open_fingers, w)
            if hits:
                reasons.append('lowered pose touches %s' % hits[0][0])
                continue
            lift_start = max(lift_high, lift_now, lift_min)
            blocked = None
            if check_path:
                n = max(2, int(math.ceil((lift_start - lift_low) / 0.03)))
                for k in range(1, n + 1):
                    hits = robot.contacts(lift_low + (lift_start - lift_low) * k / n, q, ignore, open_fingers, w)
                    if hits:
                        blocked = 'vertical path touches %s' % hits[0][0]
                        break
            q_start = None
            if blocked is None:
                # the arm's move at the start height: from where the hand is after going up and bending (it keeps
                # its world pose while the waist moves) to the planned joints, interpolated in joint space -- the
                # path the reach phase executes
                hand_w, hand_R = robot.hand()
                hand_w = hand_w + np.array([0.0, 0.0, lift_start - lift_now])
                Rs, ps = robot.torso_at(lift_start, w)
                p_start = Rs.T @ (hand_w - ps)
                q_start, _, _, _ = robot.ik(lift_start, w, p_start, Rs.T @ hand_R, robot.arm_q(), seeds=False)
                path_kind = 'joint'
                n = max(4, int(math.ceil(float(np.max(np.abs(q - q_start))) / PATH_STEP_Q)))
                for k in range(1, n + 1):                 # (the start pose is where the hand already is)
                    hits = robot.contacts(lift_start, q_start + (q - q_start) * k / n, ignore, open_fingers, w, PATH_TOL)
                    if hits:
                        path_kind = None
                        break
                if path_kind is None:
                    # the joint-space line sweeps something: a straight line of the hand instead (the live IK
                    # follows it from the start pose)
                    path_kind, qk = 'cartesian', q_start
                    n = max(4, int(math.ceil(float(np.linalg.norm(p_T - p_start)) / PATH_STEP_M)))
                    for k in range(1, n + 1):
                        qk, epk, _, _ = robot.ik(lift_start, w, p_start + (p_T - p_start) * k / n, R_T, qk, seeds=False)
                        hits = robot.contacts(lift_start, qk, ignore, open_fingers, w, PATH_TOL) if epk < 0.03 else []
                        if hits:
                            blocked = 'arm move touches %s' % hits[0][0]
                            break
            if blocked:
                reasons.append(blocked)
                continue
            return dict(q=q, p_T=p_T, R_T=R_T, R_world=R_world, waist=w, lift_low=lift_low, lift_high=lift_high,
                        lift_start=lift_start, drop=drop, ik_error_m=ep, joint_margin=margin, q_start=q_start,
                        path=path_kind), None
    return None, '; '.join(dict.fromkeys(reasons)) or 'no plan'


def note_drop(env, name):
    """Record the grip used when the object fell."""
    grip = getattr(env, '_g1d_grip', None)
    if grip and grip[0] == name and len(grip) > 2:
        env.__dict__.setdefault('_g1d_dropped', {}).setdefault(name, []).append((grip[1], list(grip[2])))


def dropped_before(env, name, style, xy):
    return any(style == s and float(np.linalg.norm(np.asarray(xy, float)[:2] - np.asarray(p, float))) < 0.03
               for s, p in (getattr(env, '_g1d_dropped', None) or {}).get(name, ()))


def grasp_plan(env, name, robot=None, trace=None):
    """(plan, None) or (None, reason) for grasping ``name`` from where the base stands now.  ``trace`` (a list)
    collects every candidate tried and why it failed."""
    robot = robot or get_robot(env)
    if robot.side != 'right':
        return None, '请切换至右臂托管'
    pts = object_points(env, name)
    centre = np.asarray(env.ctrl.obj_pos(name + '_main'), float)
    low, high = env.ctrl._obj_z_range(name + '_main')
    top, bottom = float(centre[2] + high), float(centre[2] + low)
    support = env.states[name].get('support_z')
    support = float(support) if support is not None else bottom
    sh = robot.shoulder_at(robot.lift(), robot.waist())
    phi0 = math.atan2(centre[1] - sh[1], centre[0] - sh[0])
    z_mid = float(np.clip(centre[2], support + SUPPORT_CLEAR, max(top - 0.012, support + SUPPORT_CLEAR)))
    forward, steep = [], []                           # (style, R_world, grasp xy, width, depth, phi)
    xy0 = pts[:, :2] - pts[:, :2].mean(0)
    ev = np.linalg.eigvalsh(xy0.T @ xy0 / max(len(xy0), 1))
    elongation = float(math.sqrt(max(ev[1], 1e-12) / max(ev[0], 1e-12)))
    for dphi in (0.0, 0.25, -0.25, 0.5, -0.5, 0.75, -0.75):   # forward, tilted 25 deg: how people grasp here
        phi = phi0 + dphi
        a_h = np.array([math.cos(phi), math.sin(phi)])
        c_h = np.array([-math.sin(phi), math.cos(phi)])
        along, across = pts[:, :2] @ a_h, pts[:, :2] @ c_h
        width = float(np.ptp(across))
        if width <= GRIP_MAX_WIDTH:
            near, depth = float(along.min()), float(np.ptp(along))
            mid_across = 0.5 * float(across.min() + across.max())
            long_thin = elongation > ELONGATED and float(np.ptp(xy0 @ np.linalg.eigh(xy0.T @ xy0)[1][:, 1])) > LONG_OBJECT
            spots = [float(np.mean(along))] + ([] if long_thin else [near + min(depth / 2, FINGER_REACH)])
            heights = (z_mid, min(z_mid + 0.012, top - 0.005), min(z_mid + 0.024, top - 0.005))
            for at in spots:
                forward.append(('forward', approach_frame(phi), at * a_h + mid_across * c_h, width, depth, phi, heights))
            continue
        # too wide as a whole: a narrower height band (a bottle's neck), the one nearest the centre height first
        bands = []
        for zb in np.arange(top - 0.015, support + SUPPORT_CLEAR + 0.005, -0.01):
            sel = np.abs(pts[:, 2] - zb) < 0.015
            if sel.sum() < 8:
                continue
            wb = float(np.ptp(across[sel]))
            if wb <= GRIP_MAX_WIDTH:
                bands.append((abs(zb - centre[2]), float(zb), wb, sel))
        for _, zb, wb, sel in sorted(bands)[:2]:
            xy = float(np.mean(along[sel])) * a_h + 0.5 * float(across[sel].min() + across[sel].max()) * c_h
            forward.append(('forward_band', approach_frame(phi), xy, wb, float(np.ptp(along[sel])), phi, (zb,)))
    sections = []
    for section in (narrow_section(pts, centre[:2], prefer_narrow=True), narrow_section(pts, centre[:2]),
                    narrow_section(pts, centre[:2], near_to=sh[:2])):
        if section is not None and all(np.linalg.norm(section[2] - kept[2]) >= 0.02 for kept in sections):
            sections.append(section)
    for section in sections:                          # steep, fingers across a narrow section (long objects):
        if section is None:                           # the middle first, then the end nearer the shoulder
            continue
        u, n, xy, width = section
        first = u if float(u @ (centre[:2] - sh[:2])) >= 0 else -u
        for away in (first, -first):
            for tilt in STEEP_TILTS:
                steep.append(('steep', steep_frame(n, away, tilt), xy, width, 0.0, math.atan2(away[1], away[0]),
                              (z_mid, min(z_mid + 0.012, top - 0.005), min(z_mid + 0.024, top - 0.005))))
    candidates = steep + forward if elongation > ELONGATED else forward + steep
    if not candidates:
        widest = min(float(np.ptp(pts[:, :2] @ np.array([-math.sin(phi0 + d), math.cos(phi0 + d)]))) for d in (0, .25, -.25, .5, -.5))
        return None, '物体太宽：前方侧抓最窄 %.0f mm，也没有不超过 %.0f mm 的局部可抓段' % (1000 * widest, 1000 * GRIP_MAX_WIDTH)
    reasons = []
    for style, R_world, xy, width, depth, phi, heights in candidates:
        if dropped_before(env, name, style, xy):
            reasons.append('%s: dropped before' % style)
            continue
        for z_g in heights:
            point = np.array([xy[0], xy[1], z_g])
            closed = closing_width(env, name, point, R_world)
            if closed is None:
                reasons.append('%s: nothing between the fingers' % style)
                continue
            if closed > GRIP_MAX_WIDTH:
                reasons.append('%s: closes at %.0f mm' % (style, 1000 * closed))
                continue
            around = neighbour_top(env, robot.hand()[0][:2], point[:2], skip=(name,))
            delta = max(top - z_g + TOP_CLEAR, (around + NEIGHBOUR_CLEAR) - z_g, 0.06)
            land = finger_landing(env, name, point, R_world, delta)
            if land > LAND_TOL:
                reasons.append('%s: a finger comes down on it %.0f mm high' % (style, 1000 * land))
                if trace is not None:
                    trace.append(dict(style=style, xy=np.round(xy, 3).tolist(), z=round(z_g, 3), width=round(width, 3),
                                      why='finger lands %.3f' % land))
                continue
            plan, why = _vertical_plan(robot, point, R_world, delta, open_fingers=True)
            if plan is not None:
                plan.update(object=name, point=point, width_m=width, depth_m=depth, phi=phi, delta=delta, top=top,
                            support=support, style=style, elongation=round(elongation, 2))
                return plan, None
            reasons.append('%s: %s' % (style, why))
            if trace is not None:
                trace.append(dict(style=style, xy=np.round(xy, 3).tolist(), z=round(z_g, 3), width=round(width, 3), why=why))
            if 'out of reach' in why:
                return None, '; '.join(dict.fromkeys(reasons))
            if 'lowered pose touches' not in why:
                break                                  # a higher grasp point only helps fingers that hit the support
    return None, '; '.join(dict.fromkeys(reasons))


def home_support(env, name):
    """Height of the home's floor (container interior region bottom, or the tray body)."""
    from ..motion_primitives import container_place_target, live_regions
    spec = env.specs[name]
    if spec['home'] == 'tray':
        return float(env.ctrl.obj_pos('c_tray_main')[2])
    fixture = env.fixtures[spec['home']]
    centre = np.asarray(container_place_target(env.env, fixture), float)
    regions = list(live_regions(env.env, fixture))
    if not regions:
        return float(centre[2])
    c, half, _ = min(regions, key=lambda r: float(np.linalg.norm(np.asarray(r[0], float) - centre)))
    return float(np.asarray(c, float)[2] - abs(float(np.asarray(half, float)[2])))


def place_target(env, name, align, robot):
    """Hand xy candidates for the release (best first) and the support height under the object; raises
    AssistError."""
    from ..assist import home_hand_target, stage_target
    hand = robot.hand()[0]
    offset = np.asarray(env.ctrl.obj_pos(name + '_main'), float)[:2] - hand[:2]
    if getattr(robot, 'held_offset', None) is not None:     # a virtual stand (find_stand's plan check)
        offset = np.asarray(robot.held_offset, float)
    detail = {}
    if align == 'home':
        hand_xy, detail = home_hand_target(env, name, base_xy=robot.base()[0], offset=offset)
        support = home_support(env, name)
        spec = env.specs[name]
        if spec['home'] != 'tray':
            # also the middle of the home region: the near spot may need a reach over a rim
            from ..motion_primitives import container_place_target
            centre = np.asarray(container_place_target(env.env, env.fixtures[spec['home']]), float)[:2] - offset
            return [np.asarray(hand_xy, float), centre], support, detail
    elif align == 'stage':
        stage, source = stage_target(env, name)
        if stage is None:
            raise AssistError('当前没有暂存落点；请手动对准后直接轻放')
        hand_xy, detail, support = np.asarray(stage, float)[:2] - offset, dict(stage_source=source), None
    elif align is not None:
        hand_xy, support = np.asarray(align, float)[:2] - offset, None
    else:
        hand_xy, support = hand[:2], None
    return [np.asarray(hand_xy, float)], support, detail


def place_plan(env, name, align, robot=None):
    robot = robot or get_robot(env)
    if robot.side != 'right':
        return None, '请切换至右臂托管'
    candidates, support, detail = place_target(env, name, align, robot)
    centre = np.asarray(env.ctrl.obj_pos(name + '_main'), float)
    low, _ = env.ctrl._obj_z_range(name + '_main')
    hand_p, R_world = robot.hand()
    below = float(hand_p[2] - (centre[2] + low))           # held object's bottom under the hand
    if getattr(robot, 'held_below', None) is not None:      # a hold planned ahead (layout screen)
        below = float(robot.held_below)
    if support is None:
        support = float(env.states[name].get('support_z') or surfaces_top(env))
    reasons = []
    # the hand as it holds the object now, then turned about the vertical / tilted a little (a release does not
    # need the exact grasp orientation); 1.5 cm / 0.1 rad IK tolerance (the descent stops on support anyway)
    orientations = [(0.0, 0.0)] + [(yaw, 0.0) for yaw in (0.3, -0.3)] + [(0.0, tilt) for tilt in (0.25, -0.2)]
    offset = np.asarray(getattr(robot, 'held_offset', None) if getattr(robot, 'held_offset', None) is not None
                        else centre[:2] - hand_p[:2], float)[:2]
    pts = object_points(env, name)[:, :2]
    radius = float(min(HELD_RADIUS_MAX, np.max(np.linalg.norm(pts - pts.mean(0), axis=1)))) if len(pts) else 0.03
    # Lift the carried object clear of its support before bending the waist.
    here = hand_p[:2] + offset
    lift_min = robot.lift() + max(0.0, path_ground(env, name, here, here, radius, float(hand_p[2]))
                                  + TOP_CLEAR + below - float(hand_p[2]))
    if lift_min > LIFT_MAX + 1e-3:
        return None, 'held object cannot be lifted clear of the counter under it (%.0f cm short)' % (100 * (lift_min - LIFT_MAX))
    if align not in ('home', None):
        footprint = held_footprint(env, name)
        z_rays = max(float(hand_p[2]), float(support) + 0.25)      # over the drop surface, under wall cabinets
        free, taken = [], []
        for hand_xy in candidates:
            spot = np.asarray(hand_xy, float)[:2] + offset
            rise, floor = drop_blocked(env, name, spot, footprint, z_rays)
            moves = [np.zeros(2)] + ([np.array(v) * r for r in STAGE_SHIFTS for v in ((1, 0), (-1, 0), (0, 1), (0, -1))]
                                     if align == 'stage' else [])
            for move in moves:
                if move.any():
                    rise, floor_here = drop_blocked(env, name, spot + move, footprint, z_rays)
                    if not (np.isfinite(floor_here) and abs(floor_here - floor) < 0.01):
                        continue
                if rise <= 0.015:
                    free.append(spot + move - offset)
                    break
                taken.append('%.0f cm' % (100 * rise))
        if not free:
            return None, '放下的位置被别的物体占着（高出 %s）；请换个位置' % '、'.join(dict.fromkeys(taken))
        if len(free) and not np.allclose(free[0], candidates[0]):
            detail = dict(detail, moved_from=np.round(np.asarray(candidates[0], float) + offset, 3).tolist())
        candidates = free
    arounds = [max(neighbour_top(env, hand_p[:2], hand_xy, skip=(name,)),
                   neighbour_top(env, hand_p[:2] + offset, np.asarray(hand_xy, float)[:2] + offset, skip=(name,)),
                   path_ground(env, name, hand_p[:2] + offset, np.asarray(hand_xy, float)[:2] + offset, radius,
                               float(hand_p[2])))
               for hand_xy in candidates]
    for turn, tilt in orientations:
        R_try = R_world
        if turn or tilt:
            from scipy.spatial.transform import Rotation
            axis = R_world[:, 1]                                   # the fingers' closing axis (horizontal)
            R_try = Rotation.from_rotvec([0, 0, turn]).as_matrix() @ Rotation.from_rotvec(axis * tilt).as_matrix() @ R_world
        for k, hand_xy in enumerate(candidates):
            around = arounds[k]
            for height in RELEASE_HEIGHTS:
                release = np.array([hand_xy[0], hand_xy[1], support + below + height])
                delta = max(0.06, (around + TOP_CLEAR + below) - release[2])
                plan, why = _vertical_plan(robot, release, R_try, delta, ignore=(name + '_',), tol_p=0.015, tol_r=0.10,
                                           lift_min=lift_min)
                if plan is not None:
                    plan.update(object=name, point=release, delta=delta, below=below, support=support,
                                detail=dict(detail, spot='near' if k == 0 else 'centre', release_height_m=height,
                                            turn=turn, tilt=tilt))
                    return plan, None
                reasons.append('%s +%.0f cm (turn %.1f, tilt %.2f): %s' % ('near' if k == 0 else 'centre', 100 * height,
                                                                         turn, tilt, why))
                if 'out of reach' in why:
                    break
    return None, ' | '.join(reasons[:6])


# --------------------------------------------------------------------------- travel pose
def travel_lift(env, robot):
    """Lift height that carries the hand (and what it holds) over the highest counter, waist upright."""
    held = env.observer.held
    clear, below = TRAVEL_CLEAR_EMPTY, 0.0
    if held:
        centre = np.asarray(env.ctrl.obj_pos(held + '_main'), float)
        low, _ = env.ctrl._obj_z_range(held + '_main')
        below = max(0.0, float(robot.hand()[0][2] - (centre[2] + low)))
        clear = TRAVEL_CLEAR_HELD
    need = surfaces_top(env) + below + clear
    Rt0, pt0 = robot.torso_at(0.0, 0.0)
    return float(np.clip(need - (pt0 + Rt0 @ travel_hand(robot))[2], 0.0, LIFT_MAX))


def travel_hand(robot):
    return TRAVEL_HAND * (np.array([1, -1, 1]) if robot.side == 'left' else 1.0)


def tucked(env):
    robot = get_robot(env)
    p_T, _ = robot.hand_torso()
    if (np.linalg.norm(p_T - travel_hand(robot)) < 0.05 and robot.waist() < 0.03
            and robot.lift() >= travel_lift(env, robot) - 0.02):
        return True
    last = getattr(env, '_g1d_tucked', None)
    return bool(last and last.get('held') == (env.observer.held or '') and robot.waist() < 0.03
                and np.linalg.norm(p_T - np.asarray(last['hand'])) < 0.02 and abs(robot.lift() - last['lift']) < 0.01)


# --------------------------------------------------------------------------- assists
class G1DAssist:
    kind = None
    MAX_STEPS = 600

    def __init__(self, env, params=None):
        self.env, self.params = env, dict(params or {})
        self.robot = get_robot(env)
        self.steps, self.phase, self.outcome, self.detail = 0, 'start', None, {}
        self.neutral = np.asarray(env.action_metadata()['neutral'], np.float32)
        self.grip = float(self.params.get('gripper', 1.0 if self.robot.st.grip_intent[self.robot.side] > 0 else -1.0))
        self._progress = None
        self._v = self._w = 0.0
        self.counter = 0
        self.phase_steps = {}

    # ---- requests
    def request(self, dp=None, drot=None, v=0.0, w=0.0, lift=0.0, waist=0.0):
        a = self.neutral.copy()
        if len(a) < g1d.PSEUDO_DIM:
            a = np.r_[a, np.zeros(g1d.PSEUDO_DIM - len(a), np.float32)]
        if dp is not None:
            a[0:3] = np.clip(np.asarray(dp, float) / (g1d.ARM_POS_SPEED * DT), -1, 1)
        if drot is not None:
            a[3:6] = np.clip(np.asarray(drot, float) / (g1d.ARM_ROT_SPEED * DT), -1, 1)
        a[6] = self.grip
        a[7] = v
        a[g1d.ARM_SELECT_INDEX] = 1.0 if self.robot.side == 'left' else -1.0
        a[9] = w
        a[10] = float(np.clip(lift, -1, 1))
        a[g1d.WAIST_INDEX] = float(np.clip(waist, -1, 1))
        return a

    def planned(self, p_T, R_T, waist):
        """Transform the planned target from its specified waist pitch to the measured torso frame."""
        r = self.robot
        if abs(r.waist() - waist) < 0.004:
            return p_T, R_T
        Rp, pp = r.torso_at(r.lift(), waist)
        Rt, pt = r.torso()
        return Rt.T @ (pp + Rp @ np.asarray(p_T, float) - pt), (None if R_T is None else Rt.T @ Rp @ np.asarray(R_T, float))

    def arm_toward(self, p_T, R_T=None, speed=ARM_SPEED, rot_speed=ROT_SPEED):
        """Per-step increments of the commanded hand target toward (p_T, R_T) in the torso frame.
        Returns (dp, drot, remaining position of the measured hand, remaining rotation)."""
        p_cmd, R_cmd = self.robot.target()
        dp = np.asarray(p_T, float) - p_cmd
        n = float(np.linalg.norm(dp))
        if n > speed * DT:
            dp *= speed * DT / n
        drot, rem_r = None, 0.0
        p_meas, R_meas = self.robot.hand_torso()
        if R_T is not None:
            rv = _rotvec(np.asarray(R_T, float) @ R_cmd.T)
            drot = rv * min(1.0, rot_speed * DT / max(float(np.linalg.norm(rv)), 1e-9))
            rem_r = float(np.linalg.norm(_rotvec(np.asarray(R_T, float) @ R_meas.T)))
        return dp, drot, float(np.linalg.norm(np.asarray(p_T, float) - p_meas)), rem_r

    def keep_world_orientation(self, R_world):
        """Rotation increment that keeps the hand's world orientation while the torso pitches."""
        Rt, _ = self.robot.torso()
        _, R_cmd = self.robot.target()
        rv = _rotvec((Rt.T @ R_world) @ R_cmd.T)
        return rv * min(1.0, 1.5 * ROT_SPEED * DT / max(float(np.linalg.norm(rv)), 1e-9))

    def lift_toward(self, height, rate=LIFT_FAST):
        error = height - self.robot.lift_target()
        return float(np.clip(error / (2 * g1d.LIFT_STEP_M), -rate, rate))

    def waist_toward(self, pitch, rate=WAIST_RATE):
        error = pitch - self.robot.waist_target()
        return float(np.clip(error / (g1d.WAIST_PITCH_SPEED * DT), -rate, rate))

    def waist_done(self, pitch):
        # at a limit the measured pitch may sag beyond it: that is as far as the servo goes
        sag = self.robot.waist() - pitch
        if pitch >= g1d.WAIST_PITCH_MAX - 1e-3:
            sag = min(sag, 0.0)
        elif pitch <= 1e-3:
            sag = max(sag, 0.0)
        return abs(self.robot.waist_target() - pitch) < 0.005 and abs(sag) < 0.03

    # ---- bookkeeping (same conventions as pamm.assist.Assist)
    def stalled(self, value, window, minimum):
        if self._progress is None or self._progress[0] != self.phase:
            self._progress = [self.phase, value, self.steps]
            return False
        if self._progress[1] - value > minimum:
            self._progress[1:] = [value, self.steps]
            return False
        return self.steps - self._progress[2] >= window

    def enter(self, phase):
        self.phase, self._progress, self.counter = phase, None, 0

    def finish(self, outcome, **detail):
        self.outcome = outcome
        self.detail.update(detail)
        return None

    def step(self):
        if self.outcome is not None:
            return None
        if self.steps >= int(self.params.get('max_steps', self.MAX_STEPS)):
            return self.finish('timeout', phase=self.phase)
        request = self._step()
        if request is not None:
            self.steps += 1
            self.phase_steps[self.phase] = self.phase_steps.get(self.phase, 0) + 1
        return request

    def describe(self):
        return dict(schema=SCHEMA, kind=self.kind, phase=self.phase, steps=self.steps, outcome=self.outcome,
                    detail=dict(self.detail, phase_steps=dict(self.phase_steps)), robot=g1d.ROBOT_NAME)

    # ---- shared phase sequence of grasp and release: up, bend, reach
    def _approach(self, plan, p_T, speed, next_phase):
        r = self.robot
        if self.phase == 'up':
            if r.lift_target() < plan['lift_start'] - 0.003 or abs(r.lift() - r.lift_target()) > 0.006:
                return self.request(lift=self.lift_toward(plan['lift_start']))
            self._p_world, self._R_world = r.hand()
            self.enter('bend')
        if self.phase == 'bend':
            if not self.waist_done(plan['waist']):
                if self.stalled(abs(r.waist() - plan['waist']), 45, 0.003):
                    return self.finish('blocked', phase='bend', waist=round(r.waist(), 3))
                Rt, pt = r.torso()
                dp, drot, _, _ = self.arm_toward(Rt.T @ (self._p_world - pt), Rt.T @ self._R_world, speed=2 * ARM_SPEED,
                                                 rot_speed=2 * ROT_SPEED)
                return self.request(dp=dp, drot=drot, waist=self.waist_toward(plan['waist'], WAIST_RATE * 0.6))
            self.enter('reach')
        if self.phase == 'reach':
            if plan.get('path') == 'cartesian':
                self._jpath, self._jk = (None, None, 0), 0
            if not hasattr(self, '_jpath'):
                q0, q1 = r.arm_q(), np.asarray(plan['q'], float)
                p0, _ = r.hand_torso()
                n = int(max(20, math.ceil(float(np.linalg.norm(np.asarray(p_T) - p0)) / (speed * DT)),
                            math.ceil(float(np.max(np.abs(q1 - q0))) / (1.0 * DT))))
                self._jpath, self._jk = (q0, q1, n), 0
            q0, q1, n = self._jpath
            self._jk = min(self._jk + 1, n)
            if q0 is not None and self._jk < n:
                p_s, R_s = self.planned(*r.fk_torso(q0 + (q1 - q0) * self._jk / n), plan['waist'])
                dp, drot, _, _ = self.arm_toward(p_s, R_s, speed=3 * speed, rot_speed=3 * ROT_SPEED)
                self._progress = None
                return self.request(dp=dp, drot=drot)
            dp, drot, rem, rem_r = self.arm_toward(*self.planned(p_T, plan['R_T'], plan['waist']), speed=speed)
            if rem < 0.008 and rem_r < 0.05:
                self.enter(next_phase)
                return None
            if self.stalled(rem + rem_r, 40, 0.003):
                if rem > 0.03 or rem_r > 0.15:
                    return self.finish('blocked', phase='reach', remaining_m=round(rem, 3), remaining_rad=round(rem_r, 2))
                self.enter(next_phase)
                return None
            return self.request(dp=dp, drot=drot)
        return None


class G1DTuck(G1DAssist):
    """Raise and retract the hand, straighten the waist and settle into the travel pose."""
    kind = 'tuck'
    MAX_STEPS = 900

    def __init__(self, env, params=None):
        super().__init__(env, params)
        self.held = env.observer.held
        self.goal = travel_hand(self.robot)
        self.R_world = self.robot.hand()[1]                   # orientation kept (a held object stays level)
        self.clear_lift = min(LIFT_MAX, self.robot.lift() + float(self.params.get('clear', 0.06)))
        self.detail.update(travel_hand=self.goal.tolist())
        self.enter('clear')

    def _step(self):
        r = self.robot
        if self.held and self.env.observer.held != self.held:
            note_drop(self.env, self.held)
            return self.finish('dropped', phase=self.phase, object=self.held)   # the driver regrasps it
        if self.phase == 'clear':
            if r.lift_target() >= self.clear_lift - 0.003 or r.lift_target() >= LIFT_MAX - 1e-4:
                self.enter('retract')
            else:
                return self.request(lift=self.lift_toward(self.clear_lift))
        if self.phase == 'retract':
            Rt, pt = r.torso()
            if not hasattr(self, '_level_goal'):
                hand_w = r.hand()[0]
                goal_w = pt + Rt @ self.goal
                goal_w[2] = max(goal_w[2], hand_w[2])          # back over the base, not down
                self._level_goal = Rt.T @ (goal_w - pt)
            dp, drot, rem, rem_r = self.arm_toward(self._level_goal, Rt.T @ self.R_world,
                                                   speed=ARM_SPEED * (0.5 if self.held else 1.0))
            if rem < 0.02 or self.stalled(rem, 30, 0.003):
                self.detail['retract_error_m'] = round(rem, 3)
                self.enter('unbend')
            else:
                return self.request(dp=dp, drot=drot)
        if self.phase == 'unbend':
            if not self.waist_done(0.0):
                if self.stalled(r.waist(), 45, 0.003):
                    return self.finish('blocked', phase='unbend', waist=round(r.waist(), 3))
                return self.request(drot=self.keep_world_orientation(self.R_world),
                                    waist=self.waist_toward(0.0, WAIST_RATE * (0.6 if self.held else 1.0)))
            self.lift_goal = travel_lift(self.env, r)
            self.detail['travel_lift'] = round(self.lift_goal, 3)
            self.enter('height')
        if self.phase == 'height':
            if abs(r.lift_target() - self.lift_goal) > 0.003:
                return self.request(lift=self.lift_toward(self.lift_goal), drot=self.keep_world_orientation(self.R_world))
            self.enter('pose')
        if self.phase == 'pose':
            Rt, _ = r.torso()
            dp, drot, rem, rem_r = self.arm_toward(self.goal, Rt.T @ self.R_world, speed=ARM_SPEED * (0.5 if self.held else 1.0))
            if rem < 0.015 or self.stalled(rem, 30, 0.003):
                self.counter += 1
                if self.counter > 6:
                    self._remember()
                    return self.finish('tucked', lift=round(r.lift(), 3), pose_error_m=round(rem, 3))
                return self.request()
            return self.request(dp=dp, drot=drot)
        self._remember()
        return self.finish('tucked')

    def _remember(self):
        p_T, _ = self.robot.hand_torso()
        self.env._g1d_tucked = dict(held=self.held or '', hand=np.asarray(p_T, float).tolist(), lift=float(self.robot.lift()))


STAND_RETRIES = 2                    # other stands tried when the plan fails at the stand reached
# A* obstacle inflation for this chassis (0.53 m square, 0.37 m to a corner); the PandaOmron's 0.20 m let the
# route graze stools, islands and open drawers (the column met a drawer the chassis passes under)
NAV_INFLATIONS = (0.32, 0.26, None)
DETOUR_RATIO, DETOUR_SAVING = 1.6, 1.5      # a route longer than 1.6 x straight + 1.5 m is a detour


HANGING_OBSTACLES = ('inner_box', '_door')     # body-name parts of open drawers / doors the column can meet
OBSTACLE_Z = (0.15, 1.7)             # m: anything in this height band blocks the G1-D (chassis top .. head)


def patch_nav_grid(ctrl, inflate):
    """Add the floor footprints of drawer boxes and doors that hang above the floor (open drawers stick out over
    the corridor: the chassis passes under them, the column and the hanging arm do not) to the cached A* grid
    for this inflation.  Changes only the G1-D's planning grid copy in the controller's cache."""
    grid, lo, res, nx, ny = ctrl._build_nav_grid(inflate)
    done = getattr(ctrl, '_g1d_patched_grids', set())
    if id(grid) in done:
        return
    sim = ctrl.env.sim
    m, d = sim.model._model, sim.data._data
    inf = float(ctrl._NAV_INFLATE if inflate is None else inflate)
    marked = 0
    for g in range(m.ngeom):
        name = m.body(m.geom_bodyid[g]).name
        if not any(part in name for part in HANGING_OBSTACLES) or name.startswith(ROBOT_PREFIXES):
            continue
        if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
            continue
        R = d.geom_xmat[g].reshape(3, 3)
        c = d.geom_xpos[g] + R @ m.geom_aabb[g][:3]
        half = np.abs(R) @ m.geom_aabb[g][3:]
        if c[2] + half[2] < OBSTACLE_Z[0] or c[2] - half[2] > OBSTACLE_Z[1]:
            continue
        x0, x1 = c[0] - half[0] - inf, c[0] + half[0] + inf
        y0, y1 = c[1] - half[1] - inf, c[1] + half[1] + inf
        i0, i1 = max(0, int((x0 - lo[0]) / res)), min(nx - 1, int((x1 - lo[0]) / res))
        j0, j1 = max(0, int((y0 - lo[1]) / res)), min(ny - 1, int((y1 - lo[1]) / res))
        if i0 <= i1 and j0 <= j1:
            grid[j0:j1 + 1, i0:i1 + 1] = True
            marked += 1
    done.add(id(grid))
    ctrl._g1d_patched_grids = done
    ctrl._g1d_grid_marks = marked


def route(ctrl, start, goal):
    """Find an A* route and return the path and inflation used. Prefer wider clearance unless a
    narrower route meets the detour savings threshold.
    """
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    straight = float(np.linalg.norm(goal[:2] - start[:2]))
    best = None
    for inflate in NAV_INFLATIONS:
        patch_nav_grid(ctrl, inflate)
        path = ctrl._plan_path_astar(start, goal, inflate=inflate, clear_k=1)
        if path is None:
            continue
        length = path_length(start, path)
        if best is None or (length < best[2] - DETOUR_SAVING and length < 0.67 * best[2]):
            best = (path, inflate, length)
        if best[2] <= DETOUR_RATIO * straight + DETOUR_SAVING:
            break
    if best is not None:
        patch_nav_grid(ctrl, best[1])                      # the grid of the route used (the drive replans on it)
        return best[0], best[1]
    patch_nav_grid(ctrl, NAV_INFLATIONS[-1])
    path = ctrl._plan_path_astar(start, goal, inflate=NAV_INFLATIONS[-1], clear_k=2)
    return (path, NAV_INFLATIONS[-1]) if path is not None else (None, None)


def path_length(start, path):
    points = [np.asarray(start, float)[:2]] + [np.asarray(p, float)[:2] for p in path]
    return float(sum(np.linalg.norm(b - a) for a, b in zip(points, points[1:])))


def furniture_contact(env, robot):
    """Robot parts (not the active hand) touching furniture: the base, column, torso, head or the idle arm."""
    m, d = robot.m, robot.d
    held = env.observer.held
    for c in d.contact[:d.ncon]:
        if -c.dist < 0.001:
            continue
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        for mine, other in ((b1, b2), (b2, b1)):
            if robot.robot_body[mine] and not robot.robot_body[other] and not robot.arm_body[mine]:
                name = robot.body_names[other]
                if not (held and name.startswith(held + '_')):
                    return robot.body_names[mine], name
    return None
EXCLUDE_RADIUS = 0.35                # m around a stand that did not work
STAND_VERIFY_MAX = 10                # stands whose grasp / put-down plan is computed before driving there
STAND_VERIFY_MORE = 20               # then the stands not planned yet, new directions first, when none worked
STAND_DEPTHS = (0.0, 0.06, 0.12)     # m beyond a direction's nearest clear distance whose stands are verified too
REACH_SWEET = 0.40                   # m shoulder -> target forward that verified stands are ranked by (real 0.35-0.49)
TURN_PENALTY = 0.03                  # m of ranking per rad away from the reference direction
BODY_TURNS = (0.26, 0.44)
BODY_TURN_PENALTY = 0.15             # m of ranking per rad of body turn (facing the target first when about as good)
BODY_TURN_PLANS = 12                 # extra plans for turned stands, each right after its facing stand fell out of reach
LEAVE_TURNS = tuple(k * math.pi / 8 for k in range(-8, 9) if k)   # rad of in-place turns checked before a drive
LEAVE_BACKS = np.arange(0.10, 0.61, 0.05)                         # m straight back tried to find room to turn
# (m straight ahead, rad turn) tried at the stand when the plan the next step makes fails there by a little
TRIMS = ((-0.02, 0.0), (0.02, 0.0), (0.0, 0.02), (0.0, -0.02), (-0.04, 0.0), (0.04, 0.0), (0.0, 0.04), (0.0, -0.04),
         (-0.02, 0.02), (-0.02, -0.02), (0.02, 0.02), (0.02, -0.02), (0.0, 0.06), (0.0, -0.06), (-0.06, 0.0),
         (-0.03, 0.06), (-0.03, -0.06))
TRIM_MAX = 2


def leave_point(robot, xy, yaw, pose, held=None):
    """Return a reverse waypoint that clears the base for a turn, or None when it can turn in place."""
    heading = np.array([math.cos(yaw), math.sin(yaw)])
    skip = (held + '_',) if held else ()

    def touches(p, turn):
        return any(not name.startswith(skip) for name, _ in robot.body_contacts((p, yaw + turn), **pose))

    def blocked(p):
        return sum(touches(p, a) or touches(p + STAND_MARGIN * heading, a) for a in LEAVE_TURNS)
    here = blocked(xy)
    if not here:
        return None
    best = None
    for back in LEAVE_BACKS:
        p = xy - back * heading
        if touches(p, 0.0):
            break                                          # something behind: no farther
        n = blocked(p)
        if not n:
            return p
        if n < here and (best is None or n < best[0]):
            best = (n, p)
    return None if best is None else best[1]


def travel_posed(v, lift, q):
    """Set the virtual robot to its driving posture for stance verification."""
    for a in v.lift_adr:
        v.d.qpos[a] = lift / len(v.lift_adr)
    if q is not None:
        v.d.qpos[v.st.arm[v.side]['qadr']] = q
    v.d.qpos[v.waist_adr] = 0.0
    mujoco.mj_kinematics(v.m, v.d)
    return v


def virtual_robot(robot, xy, yaw, held=None, env=None):
    """A copy of the robot view whose 'live' state has the base at (xy, yaw), arm / lift / waist as now (the travel
    pose when a drive starts) and a held object carried along: plans made with it are the plans from that stand."""
    import copy
    from .g1d_scene import place_base
    m = robot.m
    cache = getattr(robot, '_virtual_data', None)
    if cache is None:
        cache = robot._virtual_data = (mujoco.MjData(m), mujoco.MjData(m))
    v = copy.copy(robot)
    v.d, v.plan = cache
    v.d.qpos[:] = robot.d.qpos
    base0, yaw0 = robot.base()
    z0 = float(robot.d.xpos[robot.base_body][2])
    place_base(m, v.d, np.asarray(xy, float), float(yaw))
    v.held_offset = None
    if held and env is not None:
        # the object keeps its place in the hand: its xy offset from the hand turns with the base (place_target reads
        # the object's live position, which a virtual stand does not move)
        dyaw = float(yaw) - yaw0
        c, s_ = math.cos(dyaw), math.sin(dyaw)
        live = np.asarray(env.ctrl.obj_pos(held + '_main'), float)[:2] - robot.hand()[0][:2]
        v.held_offset = np.array([c * live[0] - s_ * live[1], s_ * live[0] + c * live[1]])
        body = m.body(held + '_main').id
        while body and m.body_jntnum[body] == 0 and m.body_parentid[body]:
            body = m.body_parentid[body]
        jnt = m.body_jntadr[body]
        if jnt >= 0 and m.jnt_type[jnt] == mujoco.mjtJoint.mjJNT_FREE:
            a = m.jnt_qposadr[jnt]
            dyaw = float(yaw) - yaw0
            c, s_ = math.cos(dyaw), math.sin(dyaw)
            Rz = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.0]])
            pos = v.d.qpos[a:a + 3] - np.r_[base0, z0]
            v.d.qpos[a:a + 3] = Rz @ pos + np.r_[np.asarray(xy, float), z0]
            q = np.zeros(4)
            mujoco.mju_mulQuat(q, np.array([math.cos(dyaw / 2), 0, 0, math.sin(dyaw / 2)]), v.d.qpos[a + 3:a + 7].copy())
            v.d.qpos[a + 3:a + 7] = q
        mujoco.mj_kinematics(m, v.d)
    return v


def find_stand(env, robot, target, reference_xy=None, travel_q=None, travel_lift_h=None, exclude=(), verify=None):
    """Find a reachable stance and approach route. Rank candidates by arm reach before calling the
    optional plan verifier.
    """
    ctrl = env.ctrl
    origin, _ = robot.base()
    target = np.asarray(target, float)
    ref = (np.asarray(reference_xy, float)[:2] if reference_xy is not None else origin) - target[:2]
    if np.linalg.norm(ref) < 1e-3:
        ref = origin - target[:2]
    base_angle = math.atan2(ref[1], ref[0])
    base_z = float(robot.d.xpos[robot.base_body][2])
    pose = dict(lift=travel_lift_h, waist=0.0, q=travel_q)
    high = dict(lift=LIFT_MAX, waist=0.0, q=travel_q)
    checked, candidates = 0, []

    def stand_pose(xy, yaw, out):
        for p, raised in ((pose, False), (high, True)):
            if not robot.body_contacts((xy, yaw), **p) and not robot.body_contacts((xy - STAND_MARGIN * out, yaw), **p):
                return raised
        return None

    def routable(xy, out, yaw, raised=False):
        for back in PRESTAND_BACK:
            pre = xy + back * out
            if robot.body_contacts((pre, yaw), **pose) or (raised and robot.body_contacts((pre, yaw), **high)):
                continue
            if any(robot.body_contacts((xy + f * back * out, yaw), **(high if raised else pose)) for f in (0.66, 0.33)):
                continue
            if route(ctrl, origin, pre)[0] is not None:
                return pre
        return None

    def forward(xy, yaw, waist):
        c, s = math.cos(yaw), math.sin(yaw)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        return float((R.T @ (target - np.r_[xy, base_z]) - _shoulder_offsets(robot)[waist])[0])

    for ang in sorted(STAND_ANGLES, key=lambda a: abs(_wrap(a - base_angle))):
        turn = round(_wrap(ang - base_angle), 4)
        out = np.array([math.cos(ang), math.sin(ang)])        # from the target towards the stand
        yaw = _wrap(ang + math.pi)
        first = None
        for dist in STAND_DISTANCES:
            if first is not None and dist > first + STAND_DEPTHS[-1] + 1e-6:
                break
            xy = target[:2] + dist * out
            if any(np.linalg.norm(xy - np.asarray(e, float)[:2]) < EXCLUDE_RADIUS for e in exclude):
                continue
            waist = reach_possible(robot, xy, yaw, target)
            if waist is None:
                if first is None and dist > 0.7:
                    break                                  # too far for the arm from here on
                continue
            checked += 1
            raised = stand_pose(xy, yaw, out)
            if raised is None:
                continue
            first = dist if first is None else first
            if not any(abs(dist - first - depth) < 0.011 for depth in STAND_DEPTHS):
                continue
            row = dict(stand=xy, yaw=yaw, out=out, turn=turn, distance=round(float(dist), 2), waist=waist, raised=raised)
            if verify is None:
                pre = routable(xy, out, yaw, raised)
                if pre is None:
                    break                                  # no route to this direction: the next one
                row.pop('out')
                return dict(row, prestand=pre, checked=checked)
            row['reach'] = round(forward(xy, yaw, waist), 3)
            row['score'] = abs(row['reach'] - REACH_SWEET) + TURN_PENALTY * abs(turn)
            row['body_turn'] = 0.0
            candidates.append(row)
            side = 1.0 if getattr(robot, 'side', 'right') == 'right' else -1.0
            for body in BODY_TURNS:
                yaw_b = _wrap(yaw + side * body)
                raised_b = stand_pose(xy, yaw_b, out)
                waist_b = reach_possible(robot, xy, yaw_b, target) if raised_b is not None else None
                if waist_b is None:
                    continue
                turned = dict(row, yaw=yaw_b, raised=raised_b, waist=waist_b, body_turn=side * body,
                              reach=round(forward(xy, yaw_b, waist_b), 3))
                turned['score'] = (abs(turned['reach'] - REACH_SWEET) + TURN_PENALTY * abs(turn)
                                   + BODY_TURN_PENALTY * body)
                row.setdefault('turned', []).append(turned)
    if verify is None:
        return None
    verified, fallback, rejected, dead, planned_turns, tried = 0, None, [], set(), set(), []

    def plan_at(row, pre):
        nonlocal verified, fallback
        verified += 1
        planned_turns.add(row['turn'])
        tried.append(row)
        found = dict(stand=row['stand'], yaw=row['yaw'], prestand=pre, turn=row['turn'], distance=row['distance'],
                     waist=row['waist'], reach=row['reach'], raised=row['raised'], checked=checked,
                     candidates=len(candidates), body_turn=row.get('body_turn', 0.0))
        ok, why = verify(row['stand'], row['yaw'], row['raised'])
        found.update(verified=bool(ok), plans_checked=verified)
        if ok:
            found['rejected'] = rejected[-4:]
            return found
        rejected.append(dict(stand=np.round(row['stand'], 3).tolist(), why=str(why)[:160]))
        fallback = fallback or found
        return None

    turned_plans = [0]

    def out_of_reach(why):
        why = str(why)
        return any(k in why for k in ('out of reach', 'IK error', ' m ahead', 'beside the shoulder'))

    def try_turned(row):
        """Test the same stance with the working shoulder rotated toward the target."""
        if not row.get('turned') or not rejected or not out_of_reach(rejected[-1]['why']):
            return None
        for t in row['turned']:
            if turned_plans[0] >= BODY_TURN_PLANS:
                return None
            pre = routable(t['stand'], t['out'], t['yaw'], t['raised'])
            if pre is None:
                continue
            turned_plans[0] += 1
            found = plan_at(t, pre)
            if found is not None:
                return found
        return None

    def route_end(row):
        pre = routable(row['stand'], row['out'], row['yaw'], row['raised'])
        if pre is None and not row['raised']:
            dead.add(row['turn'])                          # no route from this side
        return pre
    for row in sorted(candidates, key=lambda r: r['score']):
        if row['turn'] in dead:
            continue
        pre = route_end(row)
        if pre is None:
            continue
        if verified - turned_plans[0] >= STAND_VERIFY_MAX:
            break
        found = plan_at(row, pre) or try_turned(row)
        if found is not None:
            return found
    left = [row for row in candidates if not any(row is p for p in tried)]
    more = 0
    while left and more < STAND_VERIFY_MORE and planned_turns:
        i = max(range(len(left)), key=lambda k: (left[k]['turn'] not in planned_turns,
                                                 min(abs(_wrap(left[k]['turn'] - p)) for p in planned_turns), -left[k]['score']))
        row = left.pop(i)
        if row['turn'] in dead:
            continue
        pre = route_end(row)
        if pre is None:
            continue
        more += 1
        found = plan_at(row, pre) or try_turned(row)
        if found is not None:
            return found
    if fallback is not None:
        fallback.update(rejected=rejected[-4:], plans_checked=verified)
    return fallback


def grasp_reference(env, name, reference_xy):
    """Where to stand for grasping an object whose footprint is elongated: off one end of its long axis (the end
    nearer the given reference), so that a forward approach runs along it and the fingers close across it."""
    pts = object_points(env, name)[:, :2]
    centre = pts.mean(0)
    xy = pts - centre
    vals, vecs = np.linalg.eigh(xy.T @ xy / max(len(xy), 1))
    if math.sqrt(max(vals[1], 1e-12) / max(vals[0], 1e-12)) < 1.6:
        return reference_xy
    u = vecs[:, 1]
    ref = np.asarray(reference_xy, float)[:2] - centre
    u = u if float(u @ ref) >= 0 else -u
    return centre + 0.6 * u


class G1DNav(G1DAssist):
    """Tuck if needed, drive the A* route to a point behind the stand, face the target, creep in."""
    kind = 'nav'
    MAX_STEPS = 5400

    def __init__(self, env, params=None):
        super().__init__(env, params)
        name = self.params.get('object') or env.interaction_context().get('target') or env.observer.held
        held = bool(name) and env.observer.held == name
        facing = self.params.get('facing')
        if facing is None and name in env.states:
            staging = bool(held and getattr(env, '_request', None) and env._request[0] == 'stage' and env._request[1] == name)
            if staging:
                from ..assist import stage_target
                facing, source = stage_target(env, name)
                if facing is None:
                    raise AssistError('没有可用的暂存落点；请手动选择位置')
                self.detail['stage_source'] = source
                facing = np.r_[np.asarray(facing, float)[:2], float(env.states[name].get('support_z') or surfaces_top(env)) + 0.05]
            elif held:
                from ..assist import home_point
                facing = np.asarray(home_point(env, name), float)
                if len(facing) < 3:
                    facing = np.r_[facing[:2], home_support(env, name) + 0.05]
            else:
                facing = np.asarray(env.ctrl.obj_pos(name + '_main'), float)
        if facing is None:
            raise AssistError('当前没有导航目标；请手动驾驶到目标附近')
        self.facing = np.asarray(facing, float)
        # the travel pose the robot will drive in (for the stand's collision check)
        r = self.robot
        R_T = r.torso_at(0.0, 0.0)[0].T @ r.hand()[1]
        lift_h = travel_lift(env, r)
        q, ep, _, _ = r.ik(lift_h, 0.0, travel_hand(r), R_T)
        travel_q = q if ep < 0.02 else None
        reference = env.interaction_context().get('stand')
        if name in env.states and not held:
            reference = grasp_reference(env, name, reference if reference is not None else r.base()[0])
        self.plan_from = None
        if name in env.states and self.params.get('facing') is None and self.params.get('verify', True):
            align = 'stage' if (held and getattr(env, '_request', None) and env._request[0] == 'stage') else 'home'

            def plan_from(robot):
                return place_plan(env, name, align, robot) if held else grasp_plan(env, name, robot)

            def verify(xy, yaw, raised=False):
                # the grasp / put-down plan from that stand, as the step after the drive will make it
                v = virtual_robot(r, xy, yaw, held=name if held else None, env=env)
                if not held:                                   # arriving tucked (a held object is carried tucked
                    travel_posed(v, LIFT_MAX if raised else lift_h, travel_q)     # already: its hold is the live one)
                plan, why = plan_from(v)
                return plan is not None, why
            self.plan_from = plan_from
        else:
            verify = None
        self.verify, self.trims = verify, 0
        found = find_stand(env, r, self.facing, reference, travel_q, lift_h, exclude=self.params.get('exclude', ()),
                           verify=verify)
        if found is None:
            raise AssistError('请手动驾驶到目标附近的可达站位')
        self.stand, self.yaw_goal, self.prestand = found['stand'], found['yaw'], found['prestand']
        self.body_turn = float(found.get('body_turn') or 0.0)
        self.raised = bool(found.get('raised'))
        origin, yaw0 = r.base()
        self.leave = leave_point(r, origin, yaw0, dict(lift=lift_h, waist=0.0, q=travel_q), name if held else None)
        path, self.inflation = (None, None) if self.leave is None else route(env.ctrl, self.leave, self.prestand)
        if path is None:
            self.leave = None
            path, self.inflation = route(env.ctrl, origin, self.prestand)
        self.path = [np.asarray(p, float)[:2] for p in path or ()] or [self.prestand]
        if np.linalg.norm(self.path[-1] - self.prestand) > 1e-6:
            self.path.append(self.prestand)
        self.index, self.replans = 0, 0
        self.held_at_start = env.observer.held
        self.tuck = None if tucked(env) or not self.params.get('tuck', True) else G1DTuck(env, dict(gripper=self.grip))
        self.detail.update(object=name, stand=np.round(self.stand, 3).tolist(), prestand=np.round(self.prestand, 3).tolist(),
                           stand_turn=found['turn'], stand_distance=found['distance'], stand_waist=found['waist'],
                           stand_body_turn=round(float(found.get('body_turn') or 0.0), 2),
                           stand_checks=found['checked'], stand_reach=found.get('reach'), stand_verified=found.get('verified'),
                           stand_raised=self.raised,
                           stand_plans_checked=found.get('plans_checked'), stand_rejected=found.get('rejected'),
                           start=np.round(origin, 3).tolist(), tucked_at_start=self.tuck is None,
                           route_inflation=self.inflation,
                           leave_back_m=None if self.leave is None else round(float(np.linalg.norm(self.leave - origin)), 2),
                           path_length_m=round(float(sum(np.linalg.norm(b - a) for a, b in zip([origin] + self.path[:-1], self.path))), 2))
        self.enter('tuck' if self.tuck else 'leave' if self.leave is not None else 'drive')

    def _turn_stalled(self, error):
        """True when an in-place turn has not reduced the heading error by 0.05 rad for 3 s."""
        if abs(error) <= TURN_IN_PLACE:
            return False
        mark = getattr(self, '_turn_mark', None)
        if mark is None or abs(error) < mark[0] - 0.05:
            self._turn_mark = (abs(error), self.steps)
            return False
        return self.steps - mark[1] > 90

    def drive(self, v, w):
        held = bool(self.env.observer.held)
        v_max, w_max = (CARRY_V, CARRY_W) if held else (V_MAX, W_MAX)
        v_acc, w_acc = (CARRY_V_ACC, CARRY_W_ACC) if held else (V_ACC, W_ACC)
        if held and (getattr(self.env, '_g1d_grip', None) or (None, None))[:2] == (self.env.observer.held, 'steep'):
            w_max, w_acc = PINCH_W, PINCH_W_ACC
        v = float(np.clip(v, self._v - v_acc * DT, self._v + v_acc * DT))
        w = float(np.clip(w, self._w - w_acc * DT, self._w + w_acc * DT))
        self._v, self._w = float(np.clip(v, -v_max, v_max)), float(np.clip(w, -w_max, w_max))
        return self.request(v=self._v, w=self._w)

    def stopping(self):
        return abs(self._v) > 1e-3 or abs(self._w) > 1e-3

    def _lookahead(self, position):
        left, here = LOOKAHEAD, position
        for point in self.path[self.index:]:
            step = float(np.linalg.norm(point - here))
            if step >= left:
                return here + (point - here) * (left / max(step, 1e-9))
            left -= step
            here = point
        return here

    def _step(self):
        if self.phase == 'tuck':
            request = self.tuck.step()
            if request is not None:
                return request
            self.detail['tuck'] = self.tuck.outcome
            if self.tuck.outcome != 'tucked':
                return self.finish('tuck_failed', tuck=self.tuck.describe())
            self.enter('leave' if self.leave is not None else 'drive')
        position, yaw = self.robot.base()
        if self.held_at_start and self.env.observer.held != self.held_at_start:
            if self.stopping():
                return self.drive(0.0, 0.0)
            note_drop(self.env, self.held_at_start)
            return self.finish('dropped', phase=self.phase, at=position.tolist(), object=self.held_at_start)
        if self.phase == 'leave':
            # straight back along the way in, then the route (planned from there) turns in place with room
            behind = float((position - self.leave) @ np.array([math.cos(yaw), math.sin(yaw)]))
            bump = furniture_contact(self.env, self.robot)
            if behind < 0.015 or bump is not None or self.stalled(behind, 30, 0.004):
                if bump is not None:
                    self.detail.setdefault('bumps', []).append(dict(step=self.env.steps, parts=list(bump)))
                if self.stopping():
                    return self.drive(0.0, 0.0)
                self.detail['leave_left_m'] = round(behind, 3)
                self.enter('drive')
                return self.drive(0.0, 0.0)
            return self.drive(-min(CREEP_SPEED, 1.5 * behind + 0.02), 0.0)
        if self.phase == 'drive':
            while self.index < len(self.path) - 1 and np.linalg.norm(self.path[self.index] - position) < 0.15:
                self.index += 1
            remaining = float(np.linalg.norm(self.path[self.index] - position)) + sum(
                float(np.linalg.norm(b - a)) for a, b in zip(self.path[self.index:], self.path[self.index + 1:]))
            if remaining < ARRIVE_TOL or (remaining < 0.12 and self.stalled(remaining, 20, 0.005)):
                self.enter('turn')
                return self._step()
            target = self._lookahead(position)
            error = _wrap(math.atan2(target[1] - position[1], target[0] - position[0]) - yaw)
            reverse = remaining < 0.25 and abs(error) > math.pi / 2
            if reverse:
                error = _wrap(error + math.pi)
            bump = furniture_contact(self.env, self.robot)
            if bump is not None or self._turn_stalled(error):
                self.detail.setdefault('bumps', []).append(dict(step=self.env.steps, parts=list(bump) if bump else
                                                                'turn_in_place_stalled'))
                self._turn_mark = None
                if self.replans < 3:
                    self.replans += 1
                    self.detail['replans'] = self.replans
                    self.back = 0
                    self.enter('backoff')
                    return self._step()
                return self.finish('stuck', phase='drive', bump=bump, remaining_m=round(remaining, 3), at=position.tolist())
            if abs(error) > TURN_IN_PLACE:
                self._progress = None                          # turning in place is progress (checked above)
                return self.drive(0.0, 1.5 * error)
            self._turn_mark = None
            if self.stalled(remaining, 60, 0.02):
                if self.replans < 2:
                    self.replans += 1
                    self.detail['replans'] = self.replans
                    self.back = 0
                    self.enter('backoff')
                    return self._step()
                return self.finish('stuck', phase='drive', remaining_m=round(remaining, 3), at=position.tolist())
            acc = CARRY_V_ACC if self.env.observer.held else V_ACC
            cap = math.sqrt(2 * acc * 0.8 * max(remaining - 0.02, 0.0)) + 0.02
            v = min(V_MAX * math.cos(error), cap)
            return self.drive(-v if reverse else v, 1.5 * error)
        if self.phase == 'backoff':
            self.back += 1
            if self.back <= 30:
                return self.drive(-0.08, 0.0)
            if self.stopping():
                return self.drive(0.0, 0.0)
            path, _ = route(self.env.ctrl, position, self.prestand)
            if path is None:
                # the scene changed (a door pushed open, a drawer moved): look for a stand again
                r = self.robot
                found = find_stand(self.env, r, self.facing, None, None, travel_lift(self.env, r),
                                   exclude=list(self.params.get('exclude', ())) + [self.stand.tolist()])
                if found is not None:
                    path, _ = route(self.env.ctrl, position, found['prestand'])
                if path is None:
                    return self.finish('stuck', reason='no_route_after_backoff', at=position.tolist())
                self.stand, self.yaw_goal, self.prestand = found['stand'], found['yaw'], found['prestand']
                self.body_turn = float(found.get('body_turn') or 0.0)
                self.raised = bool(found.get('raised'))
                self.detail.setdefault('restands', []).append(np.round(self.stand, 3).tolist())
            self.path, self.index = [np.asarray(p, float)[:2] for p in path] + [self.prestand], 0
            self.enter('drive')
            return self.drive(0.0, 0.0)
        if self.phase in ('turn', 'face'):
            bump = furniture_contact(self.env, self.robot)
            if bump is not None:
                self.detail.setdefault('bumps', []).append(dict(step=self.env.steps, parts=list(bump)))  # blew up once)
                if self.stopping():
                    return self.drive(0.0, 0.0)
                return self.finish('stuck', phase=self.phase, bump=list(bump), at=position.tolist())
        if self.phase == 'turn':
            heading = math.atan2(self.stand[1] - position[1], self.stand[0] - position[0]) \
                if np.linalg.norm(self.stand - position) > 0.08 else self.yaw_goal
            error = _wrap(heading - yaw)
            if abs(error) < FACE_TOL and not abs(self._w) > 0.05:
                self.enter('raise' if self.raised else 'creep')
                return self._step()
            if self._w * error < 0:
                self._progress = None                          # still slowing down from the drive's turn the
            elif self.stalled(abs(error), 60, 0.02):           # other way (the 60 steps ran out before, no contact)
                return self.finish('stuck', phase='turn', yaw_error=round(error, 3), at=position.tolist())
            return self.drive(0.0, float(np.clip(1.5 * error, -W_MAX, W_MAX)))
        if self.phase == 'raise':
            # the stand was found clear with the lift at the top (the travel hand would meet the counter front)
            r = self.robot
            if r.lift_target() < LIFT_MAX - 1e-3 or abs(r.lift() - r.lift_target()) > 0.006:
                if self.stalled(r.lift(), 60, 0.003):
                    self.detail['raise_left_m'] = round(LIFT_MAX - r.lift(), 3)
                    self.enter('creep')
                    return self._step()
                return self.request(lift=self.lift_toward(LIFT_MAX))
            self.enter('creep')
            return self._step()
        if self.phase == 'creep':
            offset = self.stand - position
            along = float(offset @ np.array([math.cos(yaw), math.sin(yaw)]))
            bump = furniture_contact(self.env, self.robot)
            if bump is not None:
                self.detail.setdefault('bumps', []).append(dict(step=self.env.steps, parts=list(bump)))
            if along < 0.015 or bump is not None or self.stalled(along, 30, 0.004):
                self.detail['creep_left_m'] = round(along, 3)
                self.enter('face')
                return self._step()
            heading = math.atan2(offset[1], offset[0]) if np.linalg.norm(offset) > 0.08 else self.yaw_goal
            v = min(CREEP_SPEED, 1.5 * along + 0.02)
            return self.drive(v, float(np.clip(1.5 * _wrap(heading - yaw), -0.3, 0.3)))
        if self.phase == 'face':
            desired = math.atan2(self.facing[1] - position[1], self.facing[0] - position[0]) + getattr(self, 'body_turn', 0.0)
            error = _wrap(desired - yaw)
            if abs(error) < FACE_TOL:
                self.enter('settle')
                return self._step()
            if self._w * error < 0:
                self._progress = None
            elif self.stalled(abs(error), 60, 0.02):
                return self.finish('stuck', phase='face', yaw_error=round(error, 3), at=position.tolist())
            return self.drive(0.0, float(np.clip(1.5 * error, -W_MAX, W_MAX)))
        if self.phase == 'settle':
            if self.stopping():
                return self.drive(0.0, 0.0)
            self.counter += 1
            if self.counter < 8:                                 # the real base keeps moving ~0.2 s after a stop
                return self.request()
            if self.verify is not None and self.trims < TRIM_MAX:
                trim = self._trim(position, yaw)
                if trim is not None:
                    self.trims += 1
                    self.trim_goal, self.trim_yaw = trim
                    self.detail.setdefault('trims', []).append(dict(
                        step=self.env.steps, along_m=round(float((trim[0] - position) @ np.array([math.cos(yaw), math.sin(yaw)])), 3),
                        turn=round(_wrap(trim[1] - yaw), 3)))
                    self.enter('trim')
                    return self._step()
            self.env._g1d_nav_arrived = dict(goal=self.stand.copy(), facing=self.facing.copy(), steps=self.env.steps,
                                             held=self.env.observer.held, verified=self.detail.get('stand_verified'))
            return self.finish('arrived', error_m=round(float(np.linalg.norm(self.stand - position)), 3),
                               target_distance_m=round(float(np.linalg.norm(self.facing[:2] - position)), 3))
        if self.phase == 'trim':
            heading = np.array([math.cos(yaw), math.sin(yaw)])
            along = float((self.trim_goal - position) @ heading)
            bump = furniture_contact(self.env, self.robot) if along > 0 else None
            if abs(along) > 0.006 and bump is None and not self.stalled(abs(along), 30, 0.003):
                return self.drive(math.copysign(min(CREEP_SPEED, 1.5 * abs(along) + 0.01), along), 0.0)
            if self.stopping():
                return self.drive(0.0, 0.0)
            self.enter('trim_turn')
        if self.phase == 'trim_turn':
            error = _wrap(self.trim_yaw - yaw)
            if abs(error) > 0.012 and not self.stalled(abs(error), 45, 0.005):
                return self.drive(0.0, float(np.clip(1.5 * error, -0.3, 0.3)))
            if self.stopping():
                return self.drive(0.0, 0.0)
            self.enter('settle')
            return self._step()
        return self.finish('arrived')

    def _trim(self, position, yaw):
        """Refine the base position for the next manipulation plan."""
        plan, _ = self.plan_from(self.robot)
        if plan is not None:
            return None
        r = self.robot
        heading = np.array([math.cos(yaw), math.sin(yaw)])
        pose = dict(lift=r.lift(), waist=r.waist(), q=r.arm_q())
        skip = (self.held_at_start + '_',) if self.held_at_start else ()
        for along, turn in TRIMS:
            xy, yaw_t = position + along * heading, _wrap(yaw + turn)
            if any(not n.startswith(skip) for n, _ in r.body_contacts((xy, yaw_t), **pose)):
                continue
            ok, _ = self.verify(xy, yaw_t, self.raised)
            if ok:
                return xy, yaw_t
        return None


class G1DGrasp(G1DAssist):
    """Open; up, bend, reach over the grasp point; lower the lift until the fingers straddle the object; close;
    raise the lift."""
    kind = 'grasp'
    MAX_STEPS = 1200

    def __init__(self, env, params=None):
        super().__init__(env, params)
        if env.observer.held:
            raise AssistError('夹爪里已有物品；先放下再抓取')
        name = self.params.get('object') or (env._request[1] if getattr(env, '_request', None) else None)
        if name not in env.states:
            raise AssistError('未知的抓取目标')
        plan, why = grasp_plan(env, name, self.robot)
        if plan is None:
            raise AssistError('当前站位抓取 %s 失败，%s' % (name, why))
        self.name, self.plan = name, plan
        self.grip = -1.0
        self.detail.update(object=name, point=np.round(plan['point'], 3).tolist(), width_mm=round(1000 * plan['width_m']),
                           waist=plan['waist'], lift_start=round(plan['lift_start'], 3), lift_low=round(plan['lift_low'], 3),
                           hand_torso=np.round(plan['p_T'], 3).tolist(), approach_phi=round(plan['phi'], 2),
                           joint_margin=round(plan['joint_margin'], 2), style=plan.get('style'),
                           elongation=plan.get('elongation'), path=plan.get('path'))
        self.enter('open')

    def _step(self):
        r, plan = self.robot, self.plan
        if self.phase == 'open':
            self.counter += 1
            if r.gap() > plan['width_m'] + 0.008 or self.counter > 45:
                self.enter('up')
            else:
                return self.request()
        if self.phase in ('up', 'bend', 'reach'):
            request = self._approach(plan, plan['p_T'], ARM_SPEED, 'lower')
            if request is not None or self.outcome is not None:
                return request
        if self.phase == 'lower':
            hand_z = r.hand()[0][2]
            goal = plan['point'][2]
            if hand_z <= goal + 0.004 or self.stalled(hand_z, 20, 0.002):
                self.detail['lower_error_m'] = round(float(hand_z - goal), 3)
                self.grip = 1.0
                self.enter('close')
                return self.request()
            dp, drot, _, _ = self.arm_toward(*self.planned(plan['p_T'], plan['R_T'], plan['waist']))
            if r.lift_target() > plan['lift_low'] + 1e-4:
                return self.request(dp=dp, drot=drot, lift=self.lift_toward(plan['lift_low'], LIFT_SLOW))
            if r.lift() > plan['lift_low'] + 0.004 and self.counter < 30:
                self.counter += 1                                # the column is still on its way down
                return self.request(dp=dp, drot=drot)
            self.detail['arm_descent'] = True                    # the column is at its planned bottom
            return self.request(dp=np.array([0, 0, -ARM_SLOW * DT]))
        if self.phase == 'close':
            self.counter += 1
            gap = r.gap()
            moving = self.counter < 10 or abs(gap - getattr(self, '_last_gap', gap)) > 2e-4
            self._last_gap = gap
            if (not moving and self.counter > 36) or self.counter > 60:   # >= 1.2 s: the squeeze builds up
                self.raise_to = min(LIFT_MAX, r.lift_target() + float(self.params.get('lift', 0.08)))
                self.enter('raise')
            return self.request()
        if self.phase == 'raise':
            if r.lift_target() >= self.raise_to - 1e-3 or r.lift_target() >= LIFT_MAX - 1e-4:
                self.counter += 1
                if self.counter > 10:
                    held = self.env.observer.held == self.name
                    self.env._g1d_grip = ((self.name, self.plan.get('style'), np.asarray(self.plan['point'], float)[:2].tolist())
                                          if held else None)
                    return self.finish('grasped' if held else 'missed', held=self.env.observer.held,
                                       gap_mm=round(1000 * r.gap(), 1))
                return self.request()
            return self.request(lift=self.lift_toward(self.raise_to, LIFT_SLOW))
        return self.finish('missed', phase=self.phase)


class G1DPlace(G1DAssist):
    """Up, bend, reach over the drop point; lower the lift until the object is supported; open; raise; pull the
    hand back."""
    kind = 'place'
    MAX_STEPS = 1200

    def __init__(self, env, params=None):
        super().__init__(env, params)
        self.name = env.observer.held
        if not self.name:
            raise AssistError('夹爪里没有物品，无法放置')
        self.grip = 1.0
        align = self.params.get('align')
        plan, why = place_plan(env, self.name, align, self.robot)
        if plan is None:
            raise AssistError('当前站位放置失败，%s' % why)
        self.plan = plan
        self.supported = 0
        self.detail.update(object=self.name, align=align, point=np.round(plan['point'], 3).tolist(), waist=plan['waist'],
                           lift_start=round(plan['lift_start'], 3), lift_low=round(plan['lift_low'], 3),
                           hand_torso=np.round(plan['p_T'], 3).tolist(), placement=plan.get('detail'), path=plan.get('path'))
        self.enter('up')

    def _step(self):
        r, plan = self.robot, self.plan
        state = self.env.states[self.name]
        if self.phase in ('up', 'bend', 'reach', 'lower') and self.env.observer.held != self.name:
            note_drop(self.env, self.name)
            return self.finish('dropped', phase=self.phase, object=self.name)
        if self.phase in ('up', 'bend', 'reach'):
            request = self._approach(plan, plan['p_T'], ARM_SPEED * 0.6, 'lower')
            if request is not None or self.outcome is not None:
                return request
        if self.phase == 'lower':
            self.supported = self.supported + 1 if state.get('supported') else 0
            hand_z = r.hand()[0][2]
            if self.supported >= 2 or self.stalled(hand_z, 18, 0.0015) or \
                    hand_z < plan['point'][2] - float(self.params.get('max_extra_descent', 0.15)):
                self.detail.update(supported=self.supported >= 2, release_error_m=round(float(hand_z - plan['point'][2]), 3))
                self.grip = -1.0
                self.enter('open')
                return self.request()
            dp, drot, _, _ = self.arm_toward(*self.planned(plan['p_T'], plan['R_T'], plan['waist']))
            if r.lift_target() > 1e-4:
                return self.request(dp=dp, drot=drot, lift=self.lift_toward(-1.0, LIFT_SLOW))
            if r.lift() > 0.004 and self.counter < 30:
                self.counter += 1
                return self.request(dp=dp, drot=drot)
            self.detail['arm_descent'] = True
            return self.request(dp=np.array([0, 0, -ARM_SLOW * DT]))
        if self.phase == 'open':
            self.counter += 1
            if self.counter > 20 and (state.get('released') or self.counter > 60):
                self.raise_to = min(LIFT_MAX, r.lift_target() + float(self.params.get('withdraw', 0.06)))
                self.enter('raise')
            return self.request()
        if self.phase == 'raise':
            if r.lift_target() >= self.raise_to - 1e-3 or r.lift_target() >= LIFT_MAX - 1e-4:
                p_T, R_T = r.target()
                back = (r.torso()[0] @ R_T[:, 2]).copy()
                back[2] = 0.0
                back = r.torso()[0].T @ (back / max(np.linalg.norm(back), 1e-9))
                self.back_to = p_T - 0.06 * back
                self.enter('withdraw')
                return self._step()
            return self.request(lift=self.lift_toward(self.raise_to, LIFT_SLOW))
        if self.phase == 'withdraw':
            dp, _, rem, _ = self.arm_toward(self.back_to, None, speed=ARM_SLOW)
            if rem < 0.01 or self.stalled(rem, 20, 0.003):
                self.enter('settle')
                return self._step()
            return self.request(dp=dp)
        if self.phase == 'settle':
            self.counter += 1
            settled = state.get('stable') is True and state.get('home') is not None
            if not state.get('released') or settled or self.counter > 30:
                return self.finish('released' if state.get('released') else 'still_held', home=state.get('home'),
                                   stable=state.get('stable'), settle_steps=self.counter)
            return self.request()
        return self.finish('released')


MOVE_TOL_P, MOVE_TOL_R = 0.006, 0.03      # m, rad: a hand move has arrived
MOVE_SPEED = 0.15                          # m/s of the hand target in a fine move
MOVE_STALL = 45                            # steps without progress before a part counts as blocked
MOVE_ARRIVED_M = 0.01                      # m: a finished hand move farther than this from its target is not "moved"
LIMIT_MARGIN_RAD = 0.03                    # rad: an arm joint the IK holds this close to its limit counts as at the limit


def _rotation(axis, angle):
    from scipy.spatial.transform import Rotation
    axis = np.asarray(axis, float)
    return Rotation.from_rotvec(axis / max(float(np.linalg.norm(axis)), 1e-12) * float(angle)).as_matrix()


class G1DMove(G1DAssist):
    """Execute operator-specified G1-D fine motion.
      grip_first, grip: 'open' | 'close'
      lift_by, lift_to (m; torso_by / torso_to mean the same), waist_by_deg, waist_to_deg
      base_by: [forward, left] (m; left must be 0), turn_by_deg (+ = left), face: [x, y] (world)
      hand_by: [dx, dy, dz] (m; the base frame forward/left/up, or the world with
      frame='world'), hand_to: [x, y, z]
      pitch_by_deg (+ = fingertips up), yaw_by_deg (+ = left, about the vertical), roll_by_deg /
      wrist_by_deg (about the
      fingers' direction)
    While the waist bends the hand keeps its place in the world (as in the grasp's bend); while
    the base or the lift
    moves it rides along.
    """
    kind = 'move'
    MAX_STEPS = 1800

    def __init__(self, env, params=None):
        super().__init__(env, params)
        p, r = self.params, self.robot
        self.held = env.observer.held
        parts = []
        if p.get('grip_first') is not None:
            parts.append(('grip', self._grip_value(p['grip_first'])))
        lift_to = p.get('lift_to', p.get('torso_to'))
        lift_by = p.get('lift_by', p.get('torso_by'))
        if lift_to is not None or lift_by is not None:
            goal = float(lift_to) if lift_to is not None else r.lift_target() + float(lift_by)
            parts.append(('lift', float(np.clip(goal, 0.0, LIFT_MAX))))
        if p.get('waist_to_deg') is not None or p.get('waist_by_deg') is not None:
            goal = (math.radians(float(p['waist_to_deg'])) if p.get('waist_to_deg') is not None
                    else r.waist_target() + math.radians(float(p['waist_by_deg'])))
            parts.append(('waist', float(np.clip(goal, 0.0, g1d.WAIST_PITCH_MAX))))
        if p.get('base_by') is not None:
            forward, left = (list(p['base_by']) + [0.0])[:2]
            if abs(float(left)) > 1e-6:
                raise AssistError('G1-D 底盘先用 turn_by_deg 或 face 转向，再用 base_by 前后移动')
            parts.append(('forward', float(forward)))
        if p.get('turn_by_deg') is not None:
            parts.append(('turn', math.radians(float(p['turn_by_deg']))))
        if p.get('face') is not None:
            parts.append(('face', np.asarray(p['face'], float)[:2]))
        if any(p.get(k) is not None for k in ('hand_by', 'hand_to')):
            parts.append(('hand', None))
        if any(p.get(k) is not None for k in ('pitch_by_deg', 'yaw_by_deg', 'roll_by_deg', 'wrist_by_deg')):
            parts.append(('rotate', None))
        if p.get('grip') is not None:
            parts.append(('grip', self._grip_value(p['grip'])))
        if not parts:
            raise AssistError('没有要移动的量')
        self.parts, self.k, self.results = parts, 0, []
        self._hand_goal = None                       # world target of the hand part, checked again when the move ends
        self.detail.update(parts=[name for name, _ in parts])
        self._begin()

    @staticmethod
    def _grip_value(word):
        if word not in ('open', 'close'):
            raise AssistError('夹爪只能是 open 或 close')
        return 1.0 if word == 'close' else -1.0

    def _begin(self):
        """Set up the current part from the robot as it is now."""
        if self.k >= len(self.parts):
            return
        name, value = self.parts[self.k]
        r = self.robot
        self.enter(name)
        self._still = 0
        if name == 'grip':
            self.grip = value
            self._gap = r.gap()
        elif name == 'waist':
            self._p_world, self._R_world = r.hand()
        elif name == 'forward':
            xy, yaw = r.base()
            self._origin, self._heading, self._goal = xy, yaw, value
        elif name in ('turn', 'face'):
            xy, yaw = r.base()
            goal = yaw + value if name == 'turn' else math.atan2(value[1] - xy[1], value[0] - xy[0])
            self._yaw_goal = goal
        elif name in ('hand', 'rotate'):
            p0, R0 = r.hand()
            xy, yaw = r.base()
            p1, R1 = p0.copy(), R0.copy()
            if name == 'hand':
                if self.params.get('hand_to') is not None:
                    p1 = np.asarray(self.params['hand_to'], float)[:3]
                else:
                    d = np.asarray(self.params['hand_by'], float)[:3]
                    if self.params.get('frame') != 'world':
                        c, s_ = math.cos(yaw), math.sin(yaw)
                        d = np.array([c * d[0] - s_ * d[1], s_ * d[0] + c * d[1], d[2]])
                    p1 = p0 + d
                self._hand_goal = p1.copy()
            else:
                fingers = R0[:, 2]                          # the fingertips point along the site's +z (the approach)
                if self.params.get('yaw_by_deg') is not None:
                    R1 = _rotation([0, 0, 1], math.radians(float(self.params['yaw_by_deg']))) @ R1
                pitch = self.params.get('pitch_by_deg')
                if pitch is not None:
                    axis = R1[:, 1]                         # the closing axis; sign so that + raises the fingertips
                    if np.cross(axis, R1[:, 2])[2] < 0:
                        axis = -axis
                    R1 = _rotation(axis, math.radians(float(pitch))) @ R1
                roll = self.params.get('roll_by_deg', self.params.get('wrist_by_deg'))
                if roll is not None:
                    R1 = _rotation(R1[:, 2], math.radians(float(roll))) @ R1
                self.detail['fingers_before'] = np.round(fingers, 3).tolist()
            self._p_goal, self._R_goal = p1, R1

    def _done(self, **result):
        name, _ = self.parts[self.k]
        self.results.append(dict(part=name, **result))
        self.k += 1
        if self.k >= len(self.parts):
            p, R = self.robot.hand()
            extra = {}
            if self._hand_goal is not None:
                # Later parts (the rotation, the grip) can shift the hand after its own part arrived: judge the end state.
                miss = float(np.linalg.norm(p - self._hand_goal))
                extra = dict(remaining_m=round(miss, 3), clamped=miss > MOVE_ARRIVED_M)
                if miss > MOVE_ARRIVED_M:
                    reason, limits = self._stop_reason()
                    for row in self.results:
                        if row['part'] == 'hand':
                            row.update(remaining_m=round(miss, 3), clamped=True)
                    return self.finish('blocked', phase='hand', results=self.results, hand=np.round(p, 3).tolist(),
                                       fingers=np.round(R[:, 2], 3).tolist(), reason=reason, limit_joints=limits, **extra)
            return self.finish('moved', results=self.results, hand=np.round(p, 3).tolist(),
                               fingers=np.round(R[:, 2], 3).tolist(), **extra)
        self._begin()
        return self._step()            # the next part starts in this step (a step without a request ends the assist)

    def _blocked(self, **result):
        name, _ = self.parts[self.k]
        self.results.append(dict(part=name, blocked=True, **result))
        p, R = self.robot.hand()
        extra = {}
        if name in ('hand', 'rotate'):
            reason, limits = self._stop_reason()
            extra = dict(reason=reason, limit_joints=limits, clamped=True, remaining_m=result.get('remaining_m'),
                         remaining_rad=result.get('left_rad'))
        return self.finish('blocked', phase=name, results=self.results, hand=np.round(p, 3).tolist(),
                           fingers=np.round(R[:, 2], 3).tolist(), **extra)

    def _limits_hit(self):
        '''Arm joints the IK holds at a limit, nearest first: [{joint, margin_deg}] (degrees left before the limit).'''
        r = self.robot
        arm = r.st.arm[r.side]
        q = np.asarray(r.st.q_ik[r.side], float)
        margins = np.minimum(q - arm['lo'], arm['hi'] - q)
        rows = sorted((float(m), g1d.ARM_JOINTS[i]) for i, m in enumerate(margins) if m < LIMIT_MARGIN_RAD)
        return [dict(joint=joint, margin_deg=round(math.degrees(max(m, 0.0)), 1)) for m, joint in rows]

    def _stop_reason(self):
        '''Why a hand or rotate part stopped short: (text for the operator, the arm joints at their limits).'''
        limits = self._limits_hit()
        if limits:
            names = '、'.join('%s（离极限 %.1f°）' % (x['joint'], x['margin_deg']) for x in limits)
            return ('手臂关节到极限：%s；手臂到不了这个位姿，请先移动底盘、升降或腰，或换一个手的朝向' % names), limits
        return '手没有到达目标且不再靠近（可能被物体或台面挡住，或超出手臂能到的范围）', []

    def _base_still(self):
        moving = abs(self._v) > 1e-3 or abs(self._w) > 1e-3
        return not moving

    def _ramp(self, v, w):
        held = bool(self.env.observer.held)
        v_max, w_max = (CARRY_V, CARRY_W) if held else (V_MAX, W_MAX)
        v_acc, w_acc = (CARRY_V_ACC, CARRY_W_ACC) if held else (V_ACC, W_ACC)
        self._v = float(np.clip(np.clip(v, self._v - v_acc * DT, self._v + v_acc * DT), -v_max, v_max))
        self._w = float(np.clip(np.clip(w, self._w - w_acc * DT, self._w + w_acc * DT), -w_max, w_max))
        return self.request(v=self._v, w=self._w)

    def _step(self):
        r = self.robot
        if self.k >= len(self.parts):
            return None
        name, value = self.parts[self.k]
        if self.held and self.env.observer.held != self.held:
            opened = any(n == 'grip' and v < 0 for n, v in self.parts[:self.k + 1])
            if not opened:
                return self.finish('dropped', phase=self.phase, object=self.held, results=self.results)
            self.detail['released'] = self.held          # the operator opened the gripper: a put-down
            self.held = None
        if name == 'grip':
            self.counter += 1
            gap = r.gap()
            self._still = self._still + 1 if abs(gap - self._gap) < 0.0005 else 0
            self._gap = gap
            if (self.counter > 8 and self._still >= 10) or self.counter > 60:
                return self._done(gap_mm=round(1000 * gap, 1))
            return self.request()
        if name == 'lift':
            if abs(r.lift_target() - value) < 0.003 and abs(r.lift() - r.lift_target()) < 0.006:
                return self._done(lift=round(r.lift(), 3))
            if self.stalled(abs(r.lift() - value), MOVE_STALL, 0.002):
                return self._blocked(lift=round(r.lift(), 3), left_m=round(value - r.lift(), 3))
            return self.request(lift=self.lift_toward(value))
        if name == 'waist':
            if self.waist_done(value):
                return self._done(waist_deg=round(math.degrees(r.waist()), 1))
            if self.stalled(abs(r.waist() - value), MOVE_STALL, 0.003):
                return self._blocked(waist_deg=round(math.degrees(r.waist()), 1), left_deg=round(math.degrees(value - r.waist()), 1))
            Rt, pt = r.torso()
            dp, drot, _, _ = self.arm_toward(Rt.T @ (self._p_world - pt), Rt.T @ self._R_world, speed=2 * ARM_SPEED,
                                             rot_speed=2 * ROT_SPEED)
            return self.request(dp=dp, drot=drot, waist=self.waist_toward(value, WAIST_RATE * 0.6))
        if name == 'forward':
            xy, _ = r.base()
            heading = np.array([math.cos(self._heading), math.sin(self._heading)])
            done = float((xy - self._origin) @ heading)
            left = self._goal - done
            if abs(left) < 0.005 or (left * self._goal < 0):
                if self._base_still():
                    return self._done(moved_m=round(done, 3))
                return self._ramp(0.0, 0.0)
            if self.stalled(abs(left), 2 * MOVE_STALL, 0.002):
                self._v = self._w = 0.0
                return self._blocked(moved_m=round(done, 3), left_m=round(left, 3))
            return self._ramp(float(np.clip(1.5 * left, -V_MAX, V_MAX)), 0.0)
        if name in ('turn', 'face'):
            _, yaw = r.base()
            err = (self._yaw_goal - yaw + math.pi) % (2 * math.pi) - math.pi
            if abs(err) < 0.015:
                if self._base_still():
                    return self._done(yaw_deg=round(math.degrees(yaw), 1))
                return self._ramp(0.0, 0.0)
            if self.stalled(abs(err), 2 * MOVE_STALL, 0.01):
                self._v = self._w = 0.0
                return self._blocked(yaw_deg=round(math.degrees(yaw), 1), left_deg=round(math.degrees(err), 1))
            return self._ramp(0.0, float(np.clip(2.0 * err, -W_MAX, W_MAX)))
        if name in ('hand', 'rotate'):
            Rt, pt = r.torso()
            p_T, R_T = Rt.T @ (self._p_goal - pt), Rt.T @ self._R_goal
            dp, drot, rem, rem_r = self.arm_toward(p_T, R_T, speed=MOVE_SPEED, rot_speed=ROT_SPEED)
            if rem < MOVE_TOL_P and rem_r < MOVE_TOL_R:
                return self._done(left_m=round(rem, 3), left_rad=round(rem_r, 3), remaining_m=round(rem, 3), clamped=False)
            if self.stalled(rem + rem_r, MOVE_STALL, 0.002):
                return self._blocked(left_m=round(rem, 3), left_rad=round(rem_r, 3), remaining_m=round(rem, 3), clamped=True)
            return self.request(dp=dp, drot=drot)
        return None


def retry_variants(kind, outcome, detail=None):
    """Select recovery parameters for the G1-D segment and its outcome."""
    detail = detail or {}
    if outcome == 'dropped':
        return []        # it fell out of the grip: grasped again differently (session _regrasp), not driven again
    if kind == 'nav':
        stands = [list(x) for x in detail.get('stands') or ([detail['stand']] if detail.get('stand') is not None else [])]
        return [dict(exclude=stands, stand_try=i) for i in range(3)]
    if kind == 'tuck':
        return [dict(stand_try=0)]
    return []


def create(env, kind, params=None):
    if kind not in KINDS:
        raise AssistError('未知的托管类型')
    return dict(nav=G1DNav, grasp=G1DGrasp, place=G1DPlace, tuck=G1DTuck, move=G1DMove)[kind](env, params)


def recommend(env):
    """The one assist that fits the planner's current request (same contract as pamm.assist.recommend)."""
    request = getattr(env, '_request', None)
    if request is None or getattr(env, '_terminated', False) or getattr(env, '_truncated', False):
        return None
    kind, name = request
    held = env.observer.held
    key = (env.steps, kind, name, held)
    cached = getattr(env, '_g1d_recommend_cache', None)
    if cached is not None and cached[0] == key:
        return dict(cached[1]) if cached[1] is not None else None
    row = _recommend(env, kind, name, held)
    env._g1d_recommend_cache = (key, row)
    return dict(row) if row is not None else None


def _retry_or_manual(env, robot, name, label, why):
    """At the stand reached the plan fails: drive to another stand (STAND_RETRIES times per object and holding
    state), then hand over to a person."""
    from ..assist import RECOMMENDATIONS
    last = getattr(env, '_g1d_nav_arrived', None)
    if last is not None and last.get('verified') is False:
        return dict(name='manual', kind=None, params={}, key=None, label='手动' + label,
                    reason='没有一个站位能规划出%s（都检查过了，这里是最近的一个；%s）：请手动完成' % (label, why[:160]),
                    object=name)
    key = (name, env.observer.held)
    tried = getattr(env, '_g1d_stand_tried', {})
    env._g1d_stand_tried = tried
    stands = tried.setdefault(key, [])
    here = robot.base()[0]
    if not any(np.linalg.norm(here - np.asarray(e)) < 0.05 for e in stands):
        stands.append(here.tolist())
    if len(stands) <= STAND_RETRIES:
        row = dict(RECOMMENDATIONS['nav'], name='nav', object=name,
                   reason='从这个站位%s不了（%s）：换一个站位再试' % (label, why[:120]))
        row['params'] = dict(row['params'], exclude=[list(e) for e in stands])
        return row
    return dict(name='manual', kind=None, params={}, key=None, label='手动' + label,
                reason='试了 %d 个站位都%s不了（%s）：请手动完成' % (len(stands), label, why), object=name)


def _at_last_stand(env, robot):
    """True when the base is still where the last navigation for the same holding state ended (a second drive
    would come back here)."""
    last = getattr(env, '_g1d_nav_arrived', None)
    return (last is not None and last.get('held') == env.observer.held
            and float(np.linalg.norm(robot.base()[0] - last['goal'])) < 0.12)


def _recommend(env, kind, name, held):
    from ..assist import RECOMMENDATIONS, stage_target
    robot = get_robot(env)
    if robot.side != 'right':
        return dict(name='manual', kind=None, params={}, key=None, label='手动操作',
                    reason='请切换至右臂托管或手动操作', object=name)
    if kind == 'stage' and held in (None, name) and stage_target(env, name)[0] is None:
        # as the Franka: skip this stage and let the planner decide again (a person may still stage it)
        return dict(name='replan', kind=None, params={}, key=None, label='跳过这次暂存',
                    reason='规划没有给出暂存落点，自动选点也找不到合适位置：跳过这次暂存，让规划器重新决定；也可以手动选一处放下',
                    object=name, replan=True)
    base_xy, base_yaw = robot.base()
    if held and held != name:
        choice, reason = 'nav', '手里拿的不是当前物品：先送到它的归宿'
    elif held:
        align = 'stage' if kind == 'stage' else 'home'
        try:
            spots, support, _ = place_target(env, name, align, robot)
        except AssistError:
            spots, support = [], None
        z = (support if support is not None else float(env.states[name].get('support_z') or surfaces_top(env))) + 0.05
        plan, why = None, 'out of reach'
        if any(reach_possible(robot, base_xy, base_yaw, np.r_[xy, z]) is not None for xy in spots):
            plan, why = place_plan(env, name, align, robot)
        if plan is not None:
            choice, reason = ('stage', '已到暂存点前：放下') if kind == 'stage' else ('home', '已到归宿前：放进去')
        elif _at_last_stand(env, robot):
            return _retry_or_manual(env, robot, name, '放', why)
        else:
            choice, reason = 'nav', '已抓起：开到落点前'
    else:
        plan, why = None, 'out of reach'
        if reach_possible(robot, base_xy, base_yaw, env.ctrl.obj_pos(name + '_main')) is not None:
            plan, why = grasp_plan(env, name, robot)
        if plan is not None:
            choice, reason = 'grasp', '已到物品前：抓起'
        elif _at_last_stand(env, robot):
            return _retry_or_manual(env, robot, name, '抓', why)
        else:
            choice, reason = 'nav', '开到当前物品前'
    if choice == 'nav' and not tucked(env):
        choice, reason = 'tuck', '先收回行驶姿态（收手、直腰、升降台升过台面），再导航：' + reason
    row = dict(RECOMMENDATIONS[choice], name=choice, reason=reason, object=name)
    if choice == 'grasp':
        row['params'] = dict(row['params'], object=name)
    return row
