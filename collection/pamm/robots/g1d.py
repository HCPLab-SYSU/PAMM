"""Register the Unitree G1-D robot, Dex1-1 grippers and 30 Hz controller."""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from copy import deepcopy
import os
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from robosuite.controllers.parts.controller import Controller
from robosuite.controllers.parts.generic.joint_pos import JointPositionController
from robosuite.models.bases import BASE_MAPPING
from robosuite.models.bases.mobile_base_model import MobileBaseModel
from robosuite.models.grippers import register_gripper
from robosuite.models.grippers.gripper_model import GripperModel
from robosuite.models.robots.manipulators.manipulator_model import ManipulatorModel
from robosuite.robots import register_robot_class

# Built by pamm/robots/g1d_build.py; set PAMM_G1D_ASSET_DIR to use another copy.
ASSET_DIR = Path(os.environ.get('PAMM_G1D_ASSET_DIR') or Path(__file__).resolve().parents[2] / 'assets' / 'g1d_dex1_v5')
ROBOT_NAME = 'G1DDex1'
SIDES = ('right', 'left')
ARM_JOINTS = ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw')
READY = {f'{s}_{j}_joint': 0.0 for s in SIDES for j in ARM_JOINTS}
PARKED = {'shoulder_roll': 0.15, 'elbow': 0.9, 'wrist_pitch': -0.9}
HANGING = {'shoulder_roll': 0.2, 'elbow': 1.4}
IK_REST_LEFT = np.array([-0.35, -0.08, 0.15, 0.58, 0.12, -0.61, 0.08])
MIRROR = np.array([1, -1, -1, 1, -1, 1, -1])
PSEUDO_SPLIT = {'right': (0, 6), 'right_gripper': (6, 7), 'base': (7, 10), 'torso': (10, 11)}
ARM_SELECT_INDEX = 8
UI_SPLITS = {'right': [0, 6], 'right_gripper': [6, 7], 'base': [7, 8], 'arm_select': [8, 9], 'base_yaw': [9, 10],
             'torso': [10, 11], 'waist': [12, 13]}
CONTROL_FREQ = 30                                      # the real teleoperation records at 30 Hz
# robosuite runs int(control_timestep / timestep) substeps: 2 ms would give 16 (31.25 Hz); 1/600 s gives 20.
SIM_TIMESTEP = 1 / 600
LIFT_SPEED_MPS = 0.06                                  # whole column; the two stages share it
LIFT_STEP_M = LIFT_SPEED_MPS / 2 / CONTROL_FREQ        # per stage per control step
LIFT_RANGE_M = 0.21                                    # per stage
LIFT_START_M = LIFT_RANGE_M
# Waist pitch (forward bend) helps reach low surfaces with the lift up.  Range and rate as in the real teleop
# program (+-0.52 rad, 0.35 rad/s); only forward bending is offered.  Waist yaw stays locked.
WAIST_PITCH_MAX, WAIST_PITCH_SPEED = 0.52, 0.35
SWITCH_TRANSITION_STEPS = 45                           # 1.5 s for the arms to swap (ready <-> hanging) after a switch
BASE_V_MAX, BASE_W_MAX = 0.2, 0.6                      # m/s, rad/s: the real teleoperation range
GRIPPER_OPEN = -1.0
GRIPPER_Q_OPEN = -0.01745                              # drive position at the measured 85 mm opening
GRIPPER_Q_CLOSED = 0.0245
GAP_AT_ZERO_M = 0.0501                                 # finger gap = GAP_AT_ZERO_M - 2 * drive position
# --- responses fitted on the real episodes (30 Hz frames)
ARM_POS_SPEED, ARM_ROT_SPEED = 0.4, 1.5               # m/s, rad/s of the pose target for a full (1.0) command
TARGET_LEAD_M, TARGET_LEAD_RAD = 0.10, 0.5
ARM_PD_KP = np.array([80, 80, 80, 80, 40, 40, 40.])     # the real arm's joint PD (N m/rad); wrist joints 40
ARM_PD_KD = np.array([3, 3, 3, 3, 1.5, 1.5, 1.5])      # N m s/rad
ARM_FILTER_ALPHA = 0.09                                # Per-step smoothing of IK targets, with a time constant of about 0.35 s.
IK_ITERS, IK_DAMPING, IK_ROT_WEIGHT, JOINT_MARGIN = 8, 0.05, 0.3, 0.02
IK_STEP_MAX, IK_REST_GAIN = 0.15, 0.05                 # rad per iteration; null-space pull toward IK_REST
BASE_DELAY_STEPS = {'forward': 6, 'yaw': 5}            # real base: dead time, then first-order response
BASE_ALPHA = {'forward': 0.4, 'yaw': 0.2}
GRIPPER_RATE = 2.0 / ((GRIPPER_Q_CLOSED - GRIPPER_Q_OPEN) * 2000) * 66.0 / CONTROL_FREQ   # 66 mm/s, normalized
# --- conventions of the real data, for the exported fields (see real_frame)
REAL_POSE_ORIGIN = (-0.004, 0.0, 0.044)                # torso-fixed frame of the real IK model, in torso_link
REAL_EE_OFFSET = 0.05                                  # end point: 5 cm along wrist_yaw_link x
REAL_GAP_PER_Q_MM = 85.0 / 5.4                         # gripper motor q 0 (closed) .. 5.4 (open) ~ 0 .. 85 mm


def _pose(values, side):
    q = np.zeros(len(ARM_JOINTS))
    for joint, value in values.items():
        mirrored = joint in ('shoulder_roll', 'shoulder_yaw', 'wrist_roll', 'wrist_yaw') and side == 'right'
        q[ARM_JOINTS.index(joint)] = -value if mirrored else value
    return q


def initial_arm_qpos(active='right'):
    q = dict(READY)
    for side in SIDES:
        for joint, value in zip(ARM_JOINTS, _pose(PARKED if side == active else HANGING, side)):
            q[f'{side}_{joint}_joint'] = float(value)
    return q


class _Dex1(GripperModel):
    side = None

    def __init__(self, idn=0):
        super().__init__(str(ASSET_DIR / f'dex1_{self.side}_gripper.xml'), idn=idn)

    def format_action(self, action):
        # GRIP controller maps [-1, 1] onto the drive range: -1 open (85 mm gap), +1 closed (about 1 mm).
        assert len(action) == self.dof
        return np.asarray(action, dtype=np.float64)

    @property
    def init_qpos(self):
        return np.array([GRIPPER_Q_OPEN, GRIPPER_Q_OPEN])

    @property
    def _important_geoms(self):
        root = ET.parse(ASSET_DIR / f'dex1_{self.side}_gripper.xml').getroot()
        found = {}
        for body in root.iter('body'):
            name = body.get('name', '')
            for key, link in (('left_finger', 'Link1_'), ('right_finger', 'Link2_')):
                if name.startswith(link):
                    geoms = [g.get('name') for g in body.findall('geom') if g.get('contype') != '0']
                    found.setdefault(key, []).extend(geoms)
                    if name == link + '3':
                        found.setdefault(key + 'pad', []).extend(geoms)
        return {'left_finger': found['left_finger'], 'right_finger': found['right_finger'],
                'left_fingerpad': found['left_fingerpad'], 'right_fingerpad': found['right_fingerpad']}


@register_gripper
class Dex1RightGripper(_Dex1):
    side = 'right'


@register_gripper
class Dex1LeftGripper(_Dex1):
    side = 'left'


class G1DMobileBase(MobileBaseModel):
    """Planar (forward, side, yaw) base; yaw turns about the wheel axle. Side velocity is always commanded 0."""

    def __init__(self, idn=0):
        super().__init__(str(ASSET_DIR / 'g1d_mobile_base.xml'), idn=idn)

    @property
    def top_offset(self):
        return np.array((0, 0, 0))

    @property
    def horizontal_radius(self):
        return 0


BASE_MAPPING['G1DMobileBase'] = G1DMobileBase


@register_robot_class('WheeledRobot')
class G1DDex1(ManipulatorModel):
    arms = list(SIDES)
    active_arm = 'right'

    def __init__(self, idn=0):
        super().__init__(str(ASSET_DIR / 'g1d_dex1_robot.xml'), idn=idn)

    @property
    def default_base(self):
        return 'G1DMobileBase'

    @property
    def default_gripper(self):
        return {'right': 'Dex1RightGripper', 'left': 'Dex1LeftGripper'}

    @property
    def default_controller_config(self):
        return {'right': 'default_g1d', 'left': 'default_g1d', 'base': 'default_mobile_base', 'torso': 'default_torso'}

    @property
    def init_qpos(self):
        q = initial_arm_qpos(self.active_arm)
        return np.array([q.get(name[len(self.naming_prefix):], 0.0) for name in self.joints])

    @property
    def init_base_qpos(self):
        return np.zeros(3)

    @property
    def init_torso_qpos(self):
        return np.full(2, LIFT_START_M)

    @property
    def base_xpos_offset(self):
        return {'bins': (-0.8, -0.15, 0.0), 'empty': (-0.8, 0.0, 0.0),
                'table': lambda table_length: (-0.22 - table_length / 2, 0.0, 0.0)}

    @property
    def top_offset(self):
        return np.array((0.0, 0.0, 1.32))

    @property
    def _horizontal_radius(self):
        return 0.38

    @property
    def arm_type(self):
        return 'bimanual'

    @property
    def _eef_name(self):
        return {'right': 'right_hand', 'left': 'left_hand'}

    def update_joints(self):
        names = list(self.all_joints)
        self._base_joints = [j for j in names if 'mobile_' in j]
        self._torso_joints = [j for j in names if 'lift_' in j]
        self._head_joints, self._legs_joints = [], []
        self._arms_joints = [j for s in SIDES for j in names if f'{s}_' in j and 'gripper' not in j]

    def update_actuators(self):
        names = list(self.all_actuators)
        self._base_actuators = [a for a in names if 'mobile_' in a]
        self._torso_actuators = [a for a in names if 'lift_' in a]
        self._head_actuators, self._legs_actuators = [], []
        self._arms_actuators = [a for s in SIDES for a in names if f'{s}_' in a and 'gripper' not in a]


def _camera_quat(forward, up=(0, 0, 1)):
    """MuJoCo camera orientation (looks along -z, image up = +y) for a view direction in the parent frame."""
    z = -np.asarray(forward, float)
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    m = np.stack([x, y, z], axis=1)
    w = np.sqrt(max(1e-12, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    return [float(w), float((m[2, 1] - m[1, 2]) / (4 * w)), float((m[0, 2] - m[2, 0]) / (4 * w)),
            float((m[1, 0] - m[0, 1]) / (4 * w))]


def _look_at(pos, target):
    return _camera_quat(np.asarray(target, float) - np.asarray(pos, float))


# Head camera pose in head_link coordinates.
HEAD_CAM = dict(pos=(0.0312, -0.0091, 0.4251), yaw_deg=-0.88, pitch_down_deg=37.30, roll_deg=2.32,
                fovy_deg=88.20)
HEAD_CAM_POS, HEAD_CAM_FOVY = HEAD_CAM['pos'], HEAD_CAM['fovy_deg']
CAMERA_IMAGE_WH = (320, 240)                           # recorded images keep the real 4:3 aspect (real: 640x480)
# Wrist camera pose in Dex1 base_link coordinates.
WRIST_CAM = dict(pos_in_base_link=(-0.0011, 0.0865, 0.0535), euler_xyz_deg=(-32.94, -0.04, -0.03), fovy_deg=73.19)
WRIST_CAM_FOVY = WRIST_CAM['fovy_deg']


def _head_cam_quat():
    from scipy.spatial.transform import Rotation
    cv_axes = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)     # columns: OpenCV x, y, z in head axes
    R = (Rotation.from_euler('ZYX', [np.radians(HEAD_CAM['yaw_deg']), np.radians(HEAD_CAM['pitch_down_deg']), 0]).as_matrix()
         @ cv_axes @ Rotation.from_euler('z', np.radians(HEAD_CAM['roll_deg'])).as_matrix())
    w, x, y, z = Rotation.from_matrix(R @ np.diag([1, -1, -1])).as_quat()[[3, 0, 1, 2]]
    return [float(w), float(x), float(y), float(z)]


def _wrist_cam(side):
    """(pos, quat) of a wrist camera in its gripper's base_link; the right one mirrors the calibrated left one."""
    from scipy.spatial.transform import Rotation
    cv_axes = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)      # columns: OpenCV x, y, z in base_link axes
    R = cv_axes @ Rotation.from_euler('XYZ', np.radians(WRIST_CAM['euler_xyz_deg'])).as_matrix()
    pos = np.array(WRIST_CAM['pos_in_base_link'], float)
    if side == 'right':
        M = np.diag([-1.0, 1.0, 1.0])
        pos, R = M @ pos, M @ R @ M
    w, x, y, z = Rotation.from_matrix(R @ np.diag([1, -1, -1])).as_quat()[[3, 0, 1, 2]]
    return pos.tolist(), [float(w), float(x), float(y), float(z)]


def robot_cameras():
    """Cameras on the robot that the real G1-D also has (recorded images)."""
    cams = {'robot0_head_camera': dict(pos=list(HEAD_CAM_POS), quat=_head_cam_quat(),
                                       camera_attribs=dict(fovy=str(HEAD_CAM_FOVY)), parent_body='robot0_head_link')}
    for side, name in (('right', 'robot0_eye_in_hand'), ('left', 'robot0_left_eye_in_hand')):
        pos, quat = _wrist_cam(side)
        cams[name] = dict(pos=pos, quat=quat, camera_attribs=dict(fovy=str(WRIST_CAM['fovy_deg'])),
                          parent_body=f'gripper0_{side}_base_link')
    return cams


def camera_configs():
    """Robot cameras plus operator / third-person cameras on the base (not lifted), clear of the lift column."""
    cams = robot_cameras()
    for name, pos, target in (('robot0_agentview_left', (-0.45, 0.42, 1.70), (0.60, -0.05, 0.80)),
                              ('robot0_agentview_right', (-0.45, -0.42, 1.70), (0.60, 0.05, 0.80)),
                              ('robot0_agentview_center', (-0.60, 0.0, 1.85), (0.65, 0.0, 0.80)),
                              ('robot0_frontview', (-0.50, 0.0, 1.60), (0.70, 0.0, 0.85))):
        cams[name] = dict(pos=list(pos), quat=_look_at(pos, target), camera_attribs=dict(fovy='60'),
                          parent_body='mobilebase0_support')
    return cams


def register_cameras():
    from robocasa.utils import camera_utils
    camera_utils.CAM_CONFIGS[ROBOT_NAME] = camera_configs()




class JointPD(JointPositionController):
    """The real arm's joint law: tau = kp (q* - q) - kd dq + gravity/Coriolis feedforward, without robosuite's
    mass-matrix scaling (which leaves a light joint such as shoulder yaw at a few N m/rad).  install_active_arm
    swaps the arm controllers to this class after every reset."""

    def update(self, force=False):
        # Only joint positions/velocities are used: skip robosuite's per-substep mass matrix and reference frames.
        if self.new_update or force:
            self.joint_pos = np.array(self.sim.data.qpos[self.qpos_index])
            self.joint_vel = np.array(self.sim.data.qvel[self.qvel_index])
            self.new_update = False

    def run_controller(self):
        self.update()
        if self.goal_qpos is None:
            self.goal_qpos = np.array(self.joint_pos)
        self.torques = (ARM_PD_KP * (np.asarray(self.goal_qpos) - self.joint_pos) - ARM_PD_KD * self.joint_vel
                        + self.torque_compensation)
        Controller.run_controller(self)
        return self.torques


def controller_config():
    arm = dict(type='JOINT_POSITION', input_type='absolute', input_max=np.pi, input_min=-np.pi,
               impedance_mode='fixed', interpolation=None, gripper=dict(type='GRIP'))
    return dict(type='HYBRID_MOBILE_BASE',
                # flattened as robosuite's load_composite_controller_config would ('arms' -> one entry per arm)
                body_parts=dict(right=deepcopy(arm), left=deepcopy(arm),
                                # absolute stage targets, integrated from the lift speed command by G1DCommand
                                torso=dict(type='JOINT_POSITION', interpolation='null', kp=2000, input_type='absolute',
                                           input_max=LIFT_RANGE_M, input_min=0.0),
                                base=dict(type='JOINT_VELOCITY_LEGACY', interpolation='null')),
                composite_controller_specific_configs=dict(
                    body_part_ordering=['right', 'right_gripper', 'left', 'left_gripper', 'base', 'torso']))


def configure_process():
    """robosuite reads this module-level timestep whenever it builds a model or controller (G1-D processes only)."""
    import robosuite.macros as macros
    macros.SIMULATION_TIMESTEP = SIM_TIMESTEP


@contextmanager
def robocasa_controller_patch():
    """robocasa.create_env looks the controller up by robot name in robosuite's directory; supply ours."""
    import robocasa.utils.env_utils as env_utils
    original = env_utils.load_composite_controller_config

    def load(controller=None, robot=None):
        if controller is None and robot == ROBOT_NAME:
            return controller_config()
        return original(controller=controller, robot=robot)

    configure_process()
    register_cameras()
    with patch.object(env_utils, 'load_composite_controller_config', load):
        yield


def create_g1d_env(env_name, side='right', **kwargs):
    """A RoboCasa environment with the G1-D, already taking the 12-dim action (see install_active_arm)."""
    from robocasa.utils.env_utils import create_env
    with robocasa_controller_patch():
        env = create_env(env_name=env_name, robots=ROBOT_NAME, control_freq=CONTROL_FREQ, **kwargs)
    install_active_arm(env, side)
    return env


# --------------------------------------------------------------------------- one-arm action layout
PSEUDO_DIM = 13                                        # PandaOmron's 12 + waist pitch speed
WAIST_INDEX = 12


def install_active_arm(env, side='right'):
    """Let ``env`` take the PandaOmron 12-dim layout; returns the command state.

    Install right after the environment is created (before any reset): robocasa's reset settles the scene
    with zero actions, which the command state turns into "hold the current pose".  After every reset or
    model reload the state rebinds itself on the next step (new model handles, JointPD arm controllers,
    the 12-dim split exposed by the robot)."""
    if getattr(type(env), '_g1d_adapter', False):
        env._active_arm.switch(side)
        return env._active_arm
    native_cls = type(env)
    state = G1DCommand(env, side)

    class ActiveArmEnv(native_cls):
        _g1d_adapter = True
        _active_arm = state

        @property
        def action_spec(self):
            return -np.ones(PSEUDO_DIM), np.ones(PSEUDO_DIM)

        @property
        def action_dim(self):
            return PSEUDO_DIM

        @property
        def native_action_dim(self):
            return self.robots[0].action_dim

        def _pre_action(self, action, policy_step=False):
            if len(action) in (PSEUDO_DIM, PSEUDO_DIM - 1):
                # robosuite calls this on every physics substep; only the first (policy_step) one is new
                action = state.expand(action) if (policy_step or state.last_native is None) else state.last_native
            assert len(action) == self.robots[0].action_dim
            self.robots[0].control(action, policy_step=policy_step)
            state.apply_waist()

    ActiveArmEnv.__name__ = 'ActiveArm' + native_cls.__name__
    env.__class__ = ActiveArmEnv
    if getattr(env, 'sim', None) is not None:
        state.bind()
    return state


def expose_pseudo_layout(robot):
    """Expose the active-arm command layout to the operator interface."""
    if getattr(type(robot), '_g1d_view', False):
        return

    class G1DRobotView(type(robot)):
        _g1d_view = True

        @property
        def _action_split_indexes(self):
            return dict(PSEUDO_SPLIT)

    G1DRobotView.__name__ = 'G1DView' + type(robot).__name__
    robot.__class__ = G1DRobotView


def _rotvec(R):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_rotvec()


def _rotmat(v):
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(v).as_matrix()


class G1DCommand:
    """Turns the 12-dim action into the native one, the way the real teleoperation drives the robot.

    action[0:6]  end-effector increment of the active arm, base frame, [-1, 1] (x ARM_POS_SPEED / ARM_ROT_SPEED)
    action[6]    gripper of the active arm: -1 open, +1 close (moves at the real gripper's command rate)
    action[7]    base forward velocity, m/s (|v| <= 0.2)
    action[8]    active arm: <= 0 right, > 0 left (the base has no lateral motion; the slot carries the arm
                 choice so that every recorded/replayed step says which arm it drives)
    action[9]    base yaw rate, rad/s (|w| <= 0.6)
    action[10]   lift speed in [-1, 1] (1 = LIFT_SPEED_MPS for the whole column)
    action[11]   robosuite mode flag, passed through
    action[12]   waist pitch speed in [-1, 1] (1 = WAIST_PITCH_SPEED forward), target kept in [0, WAIST_PITCH_MAX]
                 (12-dim actions are accepted and leave the waist where it is)
    ``last`` holds what was commanded this step (IK targets, smoothed joint commands, gripper, base, lift).
    """

    def __init__(self, env, side):
        assert side in SIDES
        self.env, self.side = env, side
        self._bound = None
        self.last, self.last_native = {}, None

    def bind(self):
        """(Re)read the model after a reset or reload; targets start at the current pose."""
        env = self.env
        robot = env.robots[0]
        steps = env.control_timestep / env.model_timestep
        assert env.control_freq == CONTROL_FREQ and abs(steps - round(steps)) < 1e-9 and int(steps) == round(steps), \
            'G1-D needs control_freq=30 and configure_process() before the environment is built'
        for s in SIDES:
            robot.composite_controller.part_controllers[s].__class__ = JointPD
        expose_pseudo_layout(robot)
        self.split = dict(robot.composite_controller._action_split_indexes)
        self.native_dim = robot.action_dim
        base = robot.composite_controller.part_controllers['base']
        assert np.allclose(base.actuator_min, -base.actuator_max)
        self.base_limits = np.array(base.actuator_max, dtype=np.float64)
        m, d = env.sim.model._model, env.sim.data._data
        self.arm = {}
        for s in SIDES:
            joints = [m.joint(f'robot0_{s}_{j}_joint') for j in ARM_JOINTS]
            rng = np.array([j.range for j in joints])
            self.arm[s] = dict(qadr=np.array([j.qposadr[0] for j in joints]), dof=np.array([j.dofadr[0] for j in joints]),
                               rest=IK_REST_LEFT if s == 'left' else IK_REST_LEFT * MIRROR,
                               lo=rng[:, 0] + JOINT_MARGIN, hi=rng[:, 1] - JOINT_MARGIN,
                               site=m.site(f'gripper0_{s}_grip_site').id, wrist=m.body(f'robot0_{s}_wrist_yaw_link').id)
        self.torso = m.body('robot0_torso_link').id
        self.scratch = mujoco.MjData(m)
        self.jacp, self.jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        self.q_ik = {s: d.qpos[self.arm[s]['qadr']].copy() for s in SIDES}
        self.q_cmd = {s: q.copy() for s, q in self.q_ik.items()}
        self.target = {s: self.hand_pose(s) for s in SIDES}
        self.grip_intent = {s: GRIPPER_OPEN for s in SIDES}
        self.grip_cmd = {s: GRIPPER_OPEN for s in SIDES}
        self.base_hist = deque([(0.0, 0.0)] * (max(BASE_DELAY_STEPS.values()) + 1), maxlen=max(BASE_DELAY_STEPS.values()) + 1)
        self.base_applied = np.zeros(2)
        self.lift_target = np.array([d.qpos[m.joint(j).qposadr[0]] for j in robot.robot_model.torso_joints])
        self.waist_act = m.actuator('robot0_waist_pitch_servo').id
        self.transition = 0
        self.waist_target = float(np.clip(d.qpos[m.joint('robot0_waist_pitch_joint').qposadr[0]], 0.0, WAIST_PITCH_MAX))
        self.last = {}
        self._bound = (id(m), id(robot.composite_controller))
        self.last_native = self._native(-1.0)

    def ensure_bound(self):
        robot = self.env.robots[0]
        if self._bound != (id(self.env.sim.model._model), id(robot.composite_controller)):
            self.bind()

    def snapshot(self):
        """Everything the next commands depend on (for checkpoints / branch restores)."""
        return deepcopy(dict(side=self.side, q_ik=self.q_ik, q_cmd=self.q_cmd, target=self.target,
                             grip_intent=self.grip_intent, grip_cmd=self.grip_cmd, base_hist=list(self.base_hist),
                             base_applied=self.base_applied, lift_target=self.lift_target, last_native=self.last_native,
                             last=self.last, waist_target=self.waist_target, transition=self.transition))

    def load(self, snap):
        self.ensure_bound()
        snap = deepcopy(snap)
        self.side, self.q_ik, self.q_cmd, self.target = snap['side'], snap['q_ik'], snap['q_cmd'], snap['target']
        self.grip_intent, self.grip_cmd = snap['grip_intent'], snap['grip_cmd']
        self.base_hist = deque(snap['base_hist'], maxlen=self.base_hist.maxlen)
        self.base_applied, self.lift_target = snap['base_applied'], snap['lift_target']
        self.last_native, self.last = snap['last_native'], snap['last']
        self.waist_target = snap.get('waist_target', 0.0)
        self.transition = snap.get('transition', 0)

    # ---------------------------------------------------------------- frames
    def _torso(self, d):
        return d.xmat[self.torso].reshape(3, 3), d.xpos[self.torso]

    def hand_pose(self, side):
        """Grasp-center pose of ``side`` in the torso frame (measured)."""
        d = self.env.sim.data._data
        Rt, pt = self._torso(d)
        sid = self.arm[side]['site']
        return Rt.T @ (d.site_xpos[sid] - pt), Rt.T @ d.site_xmat[sid].reshape(3, 3)

    def switch(self, side):
        """The previous arm goes down to hang (joint space, smoothed); the new one comes up to the ready pose."""
        assert side in SIDES
        if side == self.side:
            return
        old, self.side = self.side, side
        if self._bound is not None:
            self.q_ik[old] = _pose(HANGING, old)
            self.q_ik[side] = _pose(PARKED, side)
            self.target[side] = self._fk_pose(side, self.q_ik[side])
            self.transition = SWITCH_TRANSITION_STEPS

    def _fk_pose(self, side, q):
        """Grasp-center pose in the torso frame for arm joints q (private kinematics)."""
        m, d, ds = self.env.sim.model._model, self.env.sim.data._data, self.scratch
        ds.qpos[:] = d.qpos
        ds.qpos[self.arm[side]['qadr']] = q
        mujoco.mj_kinematics(m, ds)
        Rt, pt = ds.xmat[self.torso].reshape(3, 3), ds.xpos[self.torso]
        sid = self.arm[side]['site']
        return Rt.T @ (ds.site_xpos[sid] - pt), Rt.T @ ds.site_xmat[sid].reshape(3, 3)

    def apply_waist(self):
        if self._bound is not None:
            self.env.sim.data._data.ctrl[self.waist_act] = self.waist_target

    # ---------------------------------------------------------------- IK
    def _ik(self, side, p_w, R_w, d):
        m, ds, a = self.env.sim.model._model, self.scratch, self.arm[side]
        ds.qpos[:] = d.qpos
        q = self.q_ik[side].copy()
        for _ in range(IK_ITERS):
            ds.qpos[a['qadr']] = q
            mujoco.mj_kinematics(m, ds)
            mujoco.mj_comPos(m, ds)
            e_p = p_w - ds.site_xpos[a['site']]
            e_r = _rotvec(R_w @ ds.site_xmat[a['site']].reshape(3, 3).T)
            if np.linalg.norm(e_p) < 1e-4 and np.linalg.norm(e_r) < 1e-3:
                break
            mujoco.mj_jacSite(m, ds, self.jacp, self.jacr, a['site'])
            J = np.vstack([self.jacp[:, a['dof']], IK_ROT_WEIGHT * self.jacr[:, a['dof']]])
            e = np.concatenate([e_p, IK_ROT_WEIGHT * e_r])
            J_pinv = J.T @ np.linalg.inv(J @ J.T + IK_DAMPING ** 2 * np.eye(6))
            dq = J_pinv @ e + (np.eye(7) - J_pinv @ J) @ (IK_REST_GAIN * (a['rest'] - q))
            dq *= min(1.0, IK_STEP_MAX / max(1e-9, np.abs(dq).max()))
            q = np.clip(q + dq, a['lo'], a['hi'])
        return q

    # ---------------------------------------------------------------- one control step
    def expand(self, action):
        self.ensure_bound()
        a = np.clip(np.asarray(action, dtype=np.float64), -1, 1)
        self.switch('left' if a[8] > 0 else 'right')
        d = self.env.sim.data._data
        s = self.side
        if self.transition > 0:                                  # arms swapping: joint-space moves, no IK yet
            self.transition -= 1
            p, R = self.target[s]
        else:
            p, R = self.target[s]
            p_meas, R_meas = self.hand_pose(s)
            p = p + a[0:3] * ARM_POS_SPEED / CONTROL_FREQ
            R = _rotmat(a[3:6] * ARM_ROT_SPEED / CONTROL_FREQ) @ R
            lead = p - p_meas
            if np.linalg.norm(lead) > TARGET_LEAD_M:             # blocked hand: no wind-up
                p = p_meas + lead * TARGET_LEAD_M / np.linalg.norm(lead)
            rv = _rotvec(R @ R_meas.T)
            if np.linalg.norm(rv) > TARGET_LEAD_RAD:
                R = _rotmat(rv * TARGET_LEAD_RAD / np.linalg.norm(rv)) @ R_meas
            self.target[s] = (p, R)
            Rt, pt = self._torso(d)
            self.q_ik[s] = self._ik(s, pt + Rt @ p, Rt @ R, d)
        for side in SIDES:
            self.q_cmd[side] = self.q_cmd[side] + ARM_FILTER_ALPHA * (self.q_ik[side] - self.q_cmd[side])
        self.grip_intent[s] = GRIPPER_OPEN if a[6] <= 0 else 1.0
        for side in SIDES:
            self.grip_cmd[side] += np.clip(self.grip_intent[side] - self.grip_cmd[side], -GRIPPER_RATE, GRIPPER_RATE)
        v = float(np.clip(action[7], -BASE_V_MAX, BASE_V_MAX))
        w = float(np.clip(action[9], -BASE_W_MAX, BASE_W_MAX))
        self.base_hist.append((v, w))
        delayed = (self.base_hist[-1 - BASE_DELAY_STEPS['forward']][0], self.base_hist[-1 - BASE_DELAY_STEPS['yaw']][1])
        for i, key in enumerate(('forward', 'yaw')):
            self.base_applied[i] += BASE_ALPHA[key] * (delayed[i] - self.base_applied[i])
        self.lift_target = np.clip(self.lift_target + a[10] * LIFT_STEP_M, 0.0, LIFT_RANGE_M)
        if len(a) > WAIST_INDEX:
            self.waist_target = float(np.clip(self.waist_target + a[WAIST_INDEX] * WAIST_PITCH_SPEED / CONTROL_FREQ,
                                              0.0, WAIST_PITCH_MAX))
        self.last = dict(side=s, ik_target={k: v_.copy() for k, v_ in self.q_ik.items()},
                         joint_command={k: v_.copy() for k, v_ in self.q_cmd.items()},
                         pose_target_torso=(p.copy(), R.copy()), gripper_intent=dict(self.grip_intent),
                         gripper_command=dict(self.grip_cmd), base_command=(v, w),
                         base_applied=tuple(self.base_applied), lift_target=self.lift_target.copy(),
                         waist_target=self.waist_target)
        self.last_native = self._native(float(action[11]))
        return self.last_native

    def _native(self, mode):
        out = np.zeros(self.native_dim)
        for side in SIDES:
            a0, a1 = self.split[side]
            out[a0:a1] = self.q_cmd[side]
            g0, g1 = self.split[f'{side}_gripper']
            out[g0:g1] = self.grip_cmd[side]
        b0, b1 = self.split['base']
        out[b0:b1] = np.array([self.base_applied[0], 0.0, self.base_applied[1]]) / self.base_limits
        t0, t1 = self.split['torso']
        out[t0:t1] = self.lift_target          # both stages together, like the real single-axis column
        out[-1] = mode
        return out


# --------------------------------------------------------------------------- real-data conventions
def gripper_gap_m(drive):
    return GAP_AT_ZERO_M - 2.0 * drive


def gripper_command_gap_m(command):
    """Finger gap the GRIP controller targets for a normalized command in [-1, 1]."""
    return gripper_gap_m(GRIPPER_Q_OPEN + (command + 1) / 2 * (GRIPPER_Q_CLOSED - GRIPPER_Q_OPEN))


def real_frame(env, state):
    """This step in the field layout of the real teleop episodes (Unitree JSON), both arms.

    arm qpos: 7 joints in the real order; arm action: IK targets.  arm pose: wrist_yaw_link origin + 5 cm
    along its x, in the real IK model's torso-fixed frame, [x, y, z, roll, pitch, yaw] (extrinsic xyz).
    ee qpos: gripper in real motor units (0 closed .. 5.4 open, ~15.7 mm per unit).  torso height: lift
    column height in m.  chassis qvel: [forward m/s, yaw rad/s]."""
    from scipy.spatial.transform import Rotation
    m, d = env.sim.model._model, env.sim.data._data
    Rt, pt = d.xmat[state.torso].reshape(3, 3), d.xpos[state.torso]
    origin = pt + Rt @ np.array(REAL_POSE_ORIGIN)

    def pose(side, q=None):
        ds = state.scratch
        ds.qpos[:] = d.qpos
        if q is not None:
            ds.qpos[state.arm[side]['qadr']] = q
        mujoco.mj_kinematics(m, ds)
        b = state.arm[side]['wrist']
        Rw = ds.xmat[b].reshape(3, 3)
        p = Rt.T @ (ds.xpos[b] + Rw[:, 0] * REAL_EE_OFFSET - origin)
        return np.concatenate([p, Rotation.from_matrix(Rt.T @ Rw).as_euler('xyz')]).tolist()

    out = dict(states={}, actions={})
    last = state.last or {}
    for side in SIDES:
        q = d.qpos[state.arm[side]['qadr']]
        target = last.get('ik_target', {}).get(side, q)
        gap = gripper_gap_m(np.mean([d.qpos[m.joint(f'gripper0_{side}_Joint{k}_1').qposadr[0]] for k in (1, 2)]))
        cmd_gap = gripper_command_gap_m(last.get('gripper_command', {}).get(side, GRIPPER_OPEN))
        out['states'][f'{side}_arm'] = dict(qpos=np.asarray(q).tolist())
        out['actions'][f'{side}_arm'] = dict(qpos=np.asarray(target).tolist())
        out['states'][f'{side}_arm_pose'] = dict(qpos=pose(side))
        out['actions'][f'{side}_arm_pose'] = dict(qpos=pose(side, target))
        out['states'][f'{side}_ee'] = dict(qpos=[gap * 1000 / REAL_GAP_PER_Q_MM])
        out['actions'][f'{side}_ee'] = dict(qpos=[cmd_gap * 1000 / REAL_GAP_PER_Q_MM])
    lift = [d.qpos[m.joint(j).qposadr[0]] for j in env.robots[0].robot_model.torso_joints]
    lift_v = [d.qvel[m.joint(j).dofadr[0]] for j in env.robots[0].robot_model.torso_joints]
    out['states']['torso'] = dict(height=float(sum(lift)), qvel=float(sum(lift_v)))
    velocity = sum(d.qvel[m.joint(f'mobilebase0_joint_mobile_{j}').dofadr[0]] * d.xaxis[m.joint(f'mobilebase0_joint_mobile_{j}').id]
                   for j in ('forward', 'side'))
    heading = d.xmat[m.body('mobilebase0_base').id].reshape(3, 3)[:, 0]
    yaw_dof = m.joint('mobilebase0_joint_mobile_yaw').dofadr[0]
    out['states']['chassis'] = dict(qvel=[float(velocity @ heading), float(d.qvel[yaw_dof])])
    out['actions']['chassis'] = dict(qvel=list(last.get('base_command', (0.0, 0.0))))
    return out


def dataset_notes():
    """Conventions written into every exported G1-D episode (manifest 'robot_notes')."""
    return dict(
        robot=ROBOT_NAME, asset_dir=str(ASSET_DIR), control_hz=CONTROL_FREQ, physics_timestep_s=SIM_TIMESTEP,
        action=('13 floats, PandaOmron layout plus waist: [0:6] active-arm end-effector increment in the base frame '
                f'([-1,1] x {ARM_POS_SPEED} m/s, {ARM_ROT_SPEED} rad/s), [6] gripper (-1 open, +1 close), '
                f'[7] base forward m/s (|v|<={BASE_V_MAX}), [8] active arm (<=0 right, >0 left; no lateral motion), [9] base yaw rad/s '
                f'(|w|<={BASE_W_MAX}), [10] lift speed (1 = {LIFT_SPEED_MPS} m/s for the column), [11] mode flag, '
                f'[12] waist pitch speed (1 = {WAIST_PITCH_SPEED} rad/s forward, kept in [0, {WAIST_PITCH_MAX}] rad)'),
        native_command=('command_prev: IK joint targets (what the real robot records as the arm action), smoothed '
                        'joint commands, gripper commands, base command before/after the real-base delay, lift targets'),
        arm=dict(ik='damped least squares on the grasp center, null-space pull toward a reaching posture',
                 joint_law='tau = kp (q_cmd - q) - kd dq + gravity/Coriolis', kp=ARM_PD_KP.tolist(), kd=ARM_PD_KD.tolist(),
                 target_smoothing_alpha_per_step=ARM_FILTER_ALPHA,
                 fitted_on='real episodes 0001/0010/0060: joint rms vs real 0.066 rad (0.119 if the arm tracked instantly)'),
        base=dict(delay_steps=BASE_DELAY_STEPS, first_order_alpha=BASE_ALPHA, limits_mps_radps=[BASE_V_MAX, BASE_W_MAX]),
        gripper=dict(opening_mm=[1.1, 85.0], command_rate_mm_s=66.0, binary_commands=True,
                     real_motor_units='q = gap_mm / 15.74 (0 closed .. 5.4 open)',
                     difference='real operators release the trigger at contact; the sim command keeps closing (servo force limit 20 N)'),
        waist=f'pitch controllable 0..{WAIST_PITCH_MAX} rad forward at {WAIST_PITCH_SPEED} rad/s (real teleop limits); yaw locked',
        lift=f'starts at the top ({2 * LIFT_START_M:.2f} m column), 60 mm/s; real teleop keeps it at the lowest position',
        idle_arm='the arm not in use hangs down; on a switch it goes down and the other comes up in 1.5 s (no arm input meanwhile)',
        real_pose_convention=dict(origin_in_torso_link=list(REAL_POSE_ORIGIN), end_point='wrist_yaw_link + 5 cm along x',
                                  euler='extrinsic xyz'),
        cameras=dict(image_wh=list(CAMERA_IMAGE_WH),
                     head=dict(name='robot0_head_camera', parent='head_link', **{k: (list(v) if isinstance(v, tuple) else v)
                                                                                 for k, v in HEAD_CAM.items()},
                               calibration='16 real frames, episode 0001, edge distance 2.1 px'),
                     wrist=dict(names=['robot0_eye_in_hand', 'robot0_left_eye_in_hand'], parent='Dex1 base_link',
                                **{k: (list(v) if isinstance(v, tuple) else v) for k, v in WRIST_CAM.items()},
                                right='mirror of the left (base_link x flipped)',
                                calibration='8 real left-wrist frames, episode 0001, finger IoU 0.59'),
                     rendering='pinhole, distortion not rendered (coefficients above: x_d = x_u (1 + k1 r^2 + k2 r^4))'),
        torso_collision=('convex parts of the torso solid eroded by 14 mm (assets v5): the arms collide with it; none of '
                         'the 9858 real arm poses touches it, deeper pushes into the chest are stopped; the torso meets '
                         'furniture up to 14 mm late'),
        step_budget='max_steps of the catalog is a 20 Hz budget; at 30 Hz the same simulated time (14000 -> 21000 steps)',
        known_differences=['base speed is the real teleoperation range (0.2 m/s, 0.6 rad/s); the PandaOmron keyboard drives '
                           '0.5 m/s and turns 0.75 rad/s, so navigation takes about 2.5 times longer',
                           'scenes were admitted for the PandaOmron; some targets may be out of the G1-D reach',
                           'quality metrics jitter/singularity and ArmController helpers refer to the right hand'])
