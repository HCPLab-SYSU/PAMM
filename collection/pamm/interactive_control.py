"""Translate keyboard targets into native control actions."""
import numpy as np

PROFILE = 'keyboard_hold_v1'


def bounded_increment(error, increment, limit):
    """Limit position error while allowing motion away from an obstacle."""
    error, increment = np.asarray(error), np.asarray(increment)
    bound = np.maximum(np.abs(error), limit)
    return np.clip(error + increment, -bound, bound) - error


def base_transform(controller):
    """Match robosuite's supported native base input-to-joint transformation."""
    _, current = controller.get_base_pose()
    theta = np.arctan2(current[1, 0], current[0, 0]) - np.arctan2(
        controller.init_ori[1, 0], controller.init_ori[0, 0])
    c, s = np.cos(theta), np.sin(theta)
    forward = np.array([[c, -s], [s, c]])
    reversed_joint = getattr(controller, '_check_forward_joint_reversed', None)
    if reversed_joint is not None:
        xy = forward.T @ np.array([[0., 1.], [1., 0.]]) if reversed_joint() else forward
    elif type(controller).__name__ == 'MobileBaseJointVelocityController':
        xy = forward.T
    else:
        raise ValueError('Unsupported keyboard base controller: ' + type(controller).__name__)
    result = np.eye(3)
    result[:2, :2] = xy
    return result


def compensate_base(command, transform, friction, gain, actuator_span):
    """Compute velocity feedforward for joint Coulomb friction."""
    joint = transform @ command
    offset = np.asarray(friction) / (np.asarray(gain) * np.asarray(actuator_span))
    joint += np.where(np.abs(joint) > 1e-9, np.sign(joint) * offset, 0.)
    native = transform.T @ joint
    return native / max(1., float(np.max(np.abs(native))))


def keyboard_action(env, requested):
    """Read current controller targets and emit a bounded native 12D action."""
    from scipy.spatial.transform import Rotation
    robot = env.env.robots[0]
    parts = robot.part_controllers
    splits = robot._action_split_indexes
    action = np.asarray(requested, dtype=np.float32).copy()
    arm = parts['right']
    if arm.input_type != 'delta' or arm.input_ref_frame != 'base':
        raise ValueError('Keyboard hold requires base-relative delta OSC')
    # No update()/set_goal() here: they mutate replay controller state. These
    # geometric readers use the last controller state just as native set_goal.
    a0, a1 = splits['right']
    scale = (np.asarray(arm.output_max)-np.asarray(arm.output_min))/2
    current = arm.world_to_origin_frame(arm.ref_pos)
    goal = current if arm.goal_pos is None else arm.goal_pos
    delta = action[a0:a1].astype(float) * scale
    delta[:3] = bounded_increment(np.asarray(goal)-current, delta[:3], .04)
    if arm.goal_ori is not None:
        actual_ori = arm.goal_origin_to_eef_pose()[:3, :3]
        error = Rotation.from_matrix(arm.goal_ori @ actual_ori.T).as_rotvec()
        delta[3:] = bounded_increment(error, delta[3:], .25)
    action[a0:a1] = delta / scale
    # Desired-goal mode in BOTH keyboard groups: releasing a key must not
    # ratchet the holding reference downward to each new measured position.
    action[-1] = 1.
    if 'torso' in splits:
        start, end = splits['torso']
        torso = parts['torso']
        current = env.env.sim.data.qpos[torso.qpos_index]
        goal = current if torso.goal_qpos is None else torso.goal_qpos
        scale = (np.asarray(torso.output_max)-np.asarray(torso.output_min))/2
        error = np.asarray(goal)-current
        change = bounded_increment(error, action[start:end]*scale, .03)
        action[start:end] = np.clip((error+change)/scale, -1., 1.)
    start, end = splits['base']
    base = parts['base']
    m = env.env.sim.model
    ids = robot._ref_actuators_indexes_dict['base']
    span = (m.actuator_ctrlrange[ids, 1]-m.actuator_ctrlrange[ids, 0])/2
    gain = m.actuator_gainprm[ids, 0]
    if np.any(gain <= 0) or np.any(span <= 0):
        raise ValueError('Keyboard base requires positive velocity actuator gains')
    action[start:end] = compensate_base(action[start:end], base_transform(base),
        m.dof_frictionloss[base.qvel_index], gain, span)
    return action
