"""Robot profiles for collection, control and export."""
from __future__ import annotations

import importlib

import numpy as np


class RobotProfile:
    name = None
    action_dim = None
    # Step budget: the catalog's max_steps are written for the Franka; a slower robot gets this factor
    # (cfg 'robot_time_scale', default interactive_env.ROBOT_TIME_SCALE) on top of the control-rate scaling.
    scales_time_budget = False
    # Background stall limit (steps without a newly homed or staged object), x BACKGROUND_STALL_STEPS.
    stall_factor = 1.0
    straight_line_guidance = False
    adopts_franka_scenes = False
    assist_module = None

    drive_refuses_floor_objects = False
    plans_bound_to_stand = False
    regrasp_replans_grip = False
    regrasp_after_put_down_drop = False
    restand_other_after_missed = False
    # Maximum base displacement per control step in metres.
    base_jump_m = None

    def assists(self):
        return importlib.import_module(self.assist_module)

    def adopt_scene(self, env, ctx):
        """(ctx, source_identity) for a scene prepared (and admitted) with the PandaOmron."""
        return ctx, None

    def rest_hand(self, env):
        raise NotImplementedError

    def action_layout(self, env, splits, neutral):
        """Action splits shown to the operator; may set robot-specific neutral entries in ``neutral``."""
        return splits

    def keyboard_action(self, env, requested):
        raise NotImplementedError

    def command_snapshot(self, env):
        """Robot command state that a checkpoint must restore (None: the simulator state is enough)."""
        return None

    def load_command(self, env, snapshot):
        raise NotImplementedError

    def cameras(self, env):
        raise NotImplementedError

    def recorder_class(self):
        raise NotImplementedError

    export_fields = ()

    def state_dim(self, arrays):
        raise NotImplementedError

    def dataset_notes(self):
        return None

    def base_xy(self, env):
        raise NotImplementedError

    def deepest_contact(self, env):
        '''How far (m) the robot is pushed into the scene or into itself, or None: what makes the solver throw it.'''
        return None

    def dropped_object(self, env, origin):
        """The object a drop report did not name, if the robot can tell it (``origin``: the failed step's start)."""
        return None

    def agent_robot(self, env):
        """Robot part of the agent state when it differs from the Franka's (None: pamm.agent_state computes it)."""
        return None


class PandaOmron(RobotProfile):
    name = 'PandaOmron'
    action_dim = 12
    assist_module = 'pamm.assist'
    restand_other_after_missed = True

    def rest_hand(self, env):
        arm = env.env.robots[0].part_controllers['right']
        return np.asarray(arm.world_to_origin_frame(np.array(
            env.env.sim.data.get_site_xpos('gripper0_right_grip_site'), float)), float).tolist()

    def keyboard_action(self, env, requested):
        from ..interactive_control import keyboard_action
        return keyboard_action(env, requested)

    def cameras(self, env):
        from pamm.scene_setup import CAM_BASE, CAM_WRIST
        return [('base', CAM_BASE), ('wrist', CAM_WRIST)]

    def recorder_class(self):
        from pamm.scene_setup import _Recorder
        return _Recorder

    def state_dim(self, arrays):
        return 20


class G1DDex1(RobotProfile):
    name = 'G1DDex1'
    action_dim = 13                                  # + waist pitch speed
    scales_time_budget = True
    stall_factor = 1.5
    straight_line_guidance = True
    adopts_franka_scenes = True
    assist_module = 'pamm.robots.g1d_assist'
    drive_refuses_floor_objects = True
    plans_bound_to_stand = True
    regrasp_replans_grip = True
    regrasp_after_put_down_drop = True
    # The drive tops out at 0.0065 m/step (0.2 m/s, 30 Hz). A state with the idle gripper pressed into the torso (d6059d06:
    # 1.3 cm) makes the solver throw the base 0.2 m/step sideways on the next step, whatever is commanded.
    base_jump_m = 0.03

    def adopt_scene(self, env, ctx):
        from .g1d_scene import transplant
        from ..initial_state import identity
        from ..collection_contract import manifest_digest
        from collection.scripts.verify_scene_seed_contract import fixture_manifest
        source_room = manifest_digest({name: {k: v for k, v in fixture.items() if k in ('type', 'pos', 'size')}
                                       for name, fixture in fixture_manifest(ctx['env']).items()})
        source_state_id, _ = identity(ctx, source_room)
        with env._settings():
            ctx, report = transplant(ctx)
        return ctx, dict(robot='PandaOmron', room_identity=source_room, initial_state_id=source_state_id,
                         transplant=report)

    def rest_hand(self, env):
        return np.asarray(env.env._active_arm.hand_pose('right')[0], float).tolist()

    def action_layout(self, env, splits, neutral):
        from .g1d import UI_SPLITS, ARM_SELECT_INDEX
        neutral[ARM_SELECT_INDEX] = -1.
        return {k: list(v) for k, v in UI_SPLITS.items()}

    def keyboard_action(self, env, requested):
        # The G1-D command state bounds its pose target itself; base commands are physical.
        return np.clip(np.asarray(requested, np.float32), env.action_space.low, env.action_space.high)

    def command_snapshot(self, env):
        return env.env._active_arm.snapshot()

    def load_command(self, env, snapshot):
        env.env._active_arm.load(snapshot)

    def cameras(self, env):
        # The over-shoulder camera is blocked by the G1-D's back and head: its own head (ego) camera and the
        # active arm's wrist camera, the views the recorded images use.
        from .g1d_record import CAM_HEAD, CAM_WRIST
        return [('base', CAM_HEAD), ('wrist', CAM_WRIST[env.env._active_arm.side])]

    def recorder_class(self):
        from .g1d_record import make_recorder_class
        return make_recorder_class()

    @property
    def export_fields(self):
        from .g1d_record import EXPORT_FIELDS
        return EXPORT_FIELDS

    def state_dim(self, arrays):
        return arrays['state'].shape[1]

    def dataset_notes(self):
        from .g1d import dataset_notes
        return dataset_notes()

    def base_xy(self, env):
        from .g1d_assist import get_robot
        return [round(float(v), 3) for v in get_robot(env).base()[0]]

    def deepest_contact(self, env):
        import mujoco
        from .g1d_assist import ROBOT_PREFIXES
        m, d = env.env.sim.model._model, env.env.sim.data._data
        mujoco.mj_forward(m, d)                      # a restored state has no contacts until it is computed
        worst = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            if any(m.body(int(m.geom_bodyid[g])).name.startswith(ROBOT_PREFIXES) for g in (c.geom1, c.geom2)):
                worst = max(worst, -float(c.dist))
        return worst

    def dropped_object(self, env, origin):
        # Resolve the dropped object's name from the current step or grip.
        return (origin.get('params') or {}).get('object') or (getattr(env, '_g1d_grip', None) or (None,))[0]

    def agent_robot(self, env):
        from ..agent_state import g1d_robot_state
        return g1d_robot_state(env)


PROFILES = {p.name: p for p in (PandaOmron(), G1DDex1())}


def get(name):
    try:
        return PROFILES[name]
    except KeyError:
        raise ValueError('Unknown PAMM_ROBOT: ' + str(name)) from None


def of(env):
    return get(getattr(env, 'robot', 'PandaOmron'))
