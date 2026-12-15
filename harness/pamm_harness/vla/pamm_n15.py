"""N1.5 adapter for the actual PAMM two-camera/native-state data contract."""
import numpy as np
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.experiment.data_config import BimanualPandaGripperDataConfig


class PAMMConfig(BimanualPandaGripperDataConfig):
    video_keys = ['video.front', 'video.wrist']
    state_keys = ['state.pamm_native']
    action_keys = ['action.end_effector_position', 'action.end_effector_rotation',
                   'action.gripper_close', 'action.base_motion', 'action.control_mode']
    language_keys = ['annotation.human.task_description']
    observation_indices = [0]
    action_indices = list(range(16))
    state_normalization_modes = {'state.pamm_native': 'min_max'}
    state_target_rotations = {}
    action_normalization_modes = {key: ('binary' if key.endswith(('gripper_close', 'control_mode')) else 'min_max')
                                  for key in action_keys}


def decode_native(normalized, statistics):
    """Inverse continuous normalization and restore native +/-1 binary controls."""
    value = np.asarray(normalized, dtype=np.float32)[..., :12].copy()
    lo, hi = np.asarray(statistics['min']), np.asarray(statistics['max'])
    value = ((value + 1) * .5 * (hi - lo) + lo).astype(np.float32)
    raw = np.asarray(normalized)
    for index in (6, 11):
        value[..., index] = np.where(raw[..., index] > .5, 1., -1.)
    return value
