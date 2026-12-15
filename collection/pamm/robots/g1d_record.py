"""Recorder observation for the G1-D (one active arm at a time).

State (38 floats). Channels 0–19 describe the active arm and mobile base.
  [0:7] active arm joints (shoulder pitch/roll/yaw, elbow, wrist roll/pitch/yaw), rad
  [7] active gripper finger gap, m          [8:10] base xy, m        [10:12] cos, sin of base yaw
  [12] lift column height, m (both stages)  [13:16] active grasp-center position, world, m
  [16:20] active grasp-center quaternion (x, y, z, w; robosuite order, as in the PandaOmron state), world
then
  [20:27] right arm joints  [27:34] left arm joints  [34] right finger gap  [35] left finger gap
  [36] active arm (0 right, 1 left)  [37] waist pitch, rad (forward positive)
command_prev (38 floats): what action[t-1] made the robot do (index 0: the hold command at reset)
  [0:7] right IK targets  [7:14] left IK targets  [14:21] right joint commands (smoothed)
  [21:28] left joint commands  [28:30] gripper commands right, left (-1 open .. 1 closed)
  [30:32] base command (forward m/s, yaw rad/s)  [32:34] base command after the real-base delay
  [34:36] lift stage targets, m  [36] active arm  [37] waist pitch target, rad
Images (CAMERA_IMAGE_WH = 320x240, the real cameras' 4:3): image = head camera, wrist_image = active wrist
camera, right_wrist_image, left_wrist_image.
"""
import numpy as np

from . import g1d

CAM_HEAD = 'robot0_head_camera'
CAM_WRIST = {'right': 'robot0_eye_in_hand', 'left': 'robot0_left_eye_in_hand'}
STATE_DIM = COMMAND_DIM = 38


def _recorder_base():
    from pamm.scene_setup import _Recorder
    return _Recorder


def command_vector(state):
    last = state.last or {}
    q = lambda key, side: np.asarray(last.get(key, {}).get(side, state.q_cmd[side] if state._bound else np.zeros(7)), float)
    grip = last.get('gripper_command', {})
    return np.concatenate([q('ik_target', 'right'), q('ik_target', 'left'), q('joint_command', 'right'),
                           q('joint_command', 'left'), [grip.get('right', -1.0), grip.get('left', -1.0)],
                           list(last.get('base_command', (0.0, 0.0))), list(last.get('base_applied', (0.0, 0.0))),
                           np.asarray(last.get('lift_target', np.zeros(2)), float),
                           [0.0 if state.side == 'right' else 1.0],
                           [last.get('waist_target', getattr(state, 'waist_target', 0.0))]]).astype(np.float32)


def make_recorder_class():
    base = _recorder_base()

    class G1DRecorder(base):
        robot = g1d.ROBOT_NAME

        def _obs(self):
            from types import SimpleNamespace
            from pamm.observation_view import ObservationView
            from pamm.scene_setup import DEFERRED_IMAGE, _frame_collision
            img_w, img_h = g1d.CAMERA_IMAGE_WH
            import robosuite.utils.transform_utils as T
            env, ctrl = self.env, self.ctrl
            if getattr(self, '_observation_view', None) is None:
                self._observation_view = ObservationView(env.sim)
                if callable(getattr(env, 'close', None)):
                    previous_close = env.close

                    def close_recorded_environment():
                        self.close()
                        return previous_close()
                    env.close = close_recorded_environment
            view = self._observation_view
            d = view.refresh(env.sim)
            st = env._active_arm
            st.ensure_bound()
            side = st.side
            if getattr(self, 'render_images', True):
                head = view.render(width=img_w, height=img_h, camera_name=CAM_HEAD)
                wrists = {s: view.render(width=img_w, height=img_h, camera_name=CAM_WRIST[s]) for s in g1d.SIDES}
            else:
                head = DEFERRED_IMAGE
                wrists = {s: DEFERRED_IMAGE for s in g1d.SIDES}
            m = env.sim.model._model
            arms = {s: np.asarray(d.qpos[st.arm[s]['qadr']], float) for s in g1d.SIDES}
            gaps = {s: float(g1d.gripper_gap_m(np.mean([d.qpos[m.joint(f'gripper0_{s}_Joint{k}_1').qposadr[0]] for k in (1, 2)])))
                    for s in g1d.SIDES}
            bxy = np.asarray(d.get_body_xpos('mobilebase0_base')[:2], float)
            R = np.asarray(d.get_body_xmat('mobilebase0_base'), float).reshape(3, 3)
            yaw = float(np.arctan2(R[1, 0], R[0, 0]))
            lift = float(sum(d.qpos[m.joint(j).qposadr[0]] for j in env.robots[0].robot_model.torso_joints))
            site = f'gripper0_{side}_grip_site'
            ee = np.asarray(d.get_site_xpos(site), float)
            quat = np.asarray(T.mat2quat(np.asarray(d.get_site_xmat(site), float).reshape(3, 3)), float)
            state = np.concatenate([arms[side], [gaps[side]], bxy, [np.cos(yaw), np.sin(yaw)], [lift], ee, quat,
                                    arms['right'], arms['left'], [gaps['right'], gaps['left']],
                                    [0.0 if side == 'right' else 1.0],
                                    [d.qpos[m.joint('robot0_waist_pitch_joint').qposadr[0]]]]).astype(np.float32)
            assert state.shape == (STATE_DIM,)
            priv = []
            for o in getattr(self.reader, 'obj_specs', []):
                try:
                    priv.extend([float(x) for x in d.get_body_xpos(o['name'] + '_main')])
                    priv.extend([float(x) for x in d.get_body_xquat(o['name'] + '_main')])
                except Exception:
                    priv.extend([0.0] * 7)
            for _hn, fx in sorted(self.fixtures.items()):
                try:
                    priv.append(float(ctrl.slide_open_frac(fx)))
                except Exception:
                    priv.append(0.0)
            col, colmm = _frame_collision(SimpleNamespace(sim=view.sim))
            return {'image': np.ascontiguousarray(head, dtype=np.uint8),
                    'wrist_image': np.ascontiguousarray(wrists[side], dtype=np.uint8),
                    'right_wrist_image': np.ascontiguousarray(wrists['right'], dtype=np.uint8),
                    'left_wrist_image': np.ascontiguousarray(wrists['left'], dtype=np.uint8),
                    'state': state, 'command_prev': command_vector(st),
                    'priv': np.asarray(priv, dtype=np.float32), 'collide': bool(col), 'collide_mm': int(colmm)}

    return G1DRecorder


EXPORT_FIELDS = ('right_wrist_image', 'left_wrist_image', 'command_prev')
