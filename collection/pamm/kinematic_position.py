"""Read a world body position at the exact state boundary without forwarding live data."""
import numpy as np


class BodyPosition:
    def __init__(self, model, body='mobilebase0_base'):
        import mujoco
        self.mj, self.model = mujoco, model
        self.data = mujoco.MjData(model)
        self.body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
        if self.body < 0:
            raise ValueError('Recorded base body is absent')

    def __call__(self, data):
        self.data.qpos[:] = data.qpos
        self.data.mocap_pos[:] = data.mocap_pos
        self.data.mocap_quat[:] = data.mocap_quat
        self.mj.mj_kinematics(self.model, self.data)
        return self.data.xpos[self.body, :2].copy()


def recorded_distances(path):
    """Slide-joint differences omit the base origin's offset from its yaw pivot."""
    import json
    import mujoco
    from .replay_state import load_native_model
    with np.load(path, allow_pickle=False) as archive:
        manifest = json.loads(str(archive['replay_model_json']))
        before, after = archive['replay_step_states'], archive['replay_states'][1:]
        spec = int(archive['replay_state_spec'])
    model = load_native_model(manifest, path.parent)
    reader = BodyPosition(model)
    data = mujoco.MjData(model)
    distances = []
    for start, stop in zip(before, after):
        mujoco.mj_setState(model, data, start, spec)
        a = reader(data)
        mujoco.mj_setState(model, data, stop, spec)
        b = reader(data)
        distances.append(float(np.linalg.norm(b-a)))
    return np.asarray(distances)
