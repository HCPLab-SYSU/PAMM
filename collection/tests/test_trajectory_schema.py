import unittest
import io
import numpy as np
from pamm.trajectory_schema import component_arrays


class RawRewardsTest(unittest.TestCase):
    def test_absent_evidence_is_not_zero_and_no_total_reward_is_exported(self):
        row = dict(reward_components=dict(F=None, C=.5, S=-.2, subcomponents={}), terminal_event=0)
        arrays = component_arrays([row])
        self.assertNotIn("reward", arrays)
        self.assertTrue(np.isnan(arrays["component_F"][0]))
        self.assertAlmostEqual(arrays["component_C"][0], .5)

    def test_replay_action_roundtrip_preserves_values_lost_by_training_float32(self):
        original = np.full(12, .12345678912345678, dtype=np.float64)
        row = dict(reward_components=dict(F=None, C=.5, S=-.2), terminal_event=0,
                   action=original.astype(np.float32), replay_action=original.copy())
        stream = io.BytesIO()
        np.savez_compressed(stream, **component_arrays([row]))
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved['replay_actions'][0], original)
        self.assertTrue(np.any(row['action'].astype(np.float64) != original))

    def test_replay_requires_native_actions(self):
        row = dict(reward_components=dict(F=None, C=.5, S=-.2), terminal_event=0,
                   action=np.zeros(12, dtype=np.float32))
        self.assertNotIn('replay_actions', component_arrays([row]))


def test_interactive_replay_keeps_native_control_dtype():
    from pamm.replay_state import native_replay_actions
    original=np.array([.07716918736696243,.45,-.3],dtype=np.float32)
    row=dict(reward_components=dict(F=None,C=.5,S=-.2),
        terminal_event=0,replay_action=original.astype(np.float64))
    saved=component_arrays([row],control_action_dtype='float32')
    assert saved['replay_actions'].dtype==np.float32
    np.testing.assert_array_equal(saved['replay_actions'][0],original)
    assert str(saved['control_action_dtype'])=='float32'
    restored = native_replay_actions(row['replay_action'], {'control_action_dtype': 'float32'})
    assert restored.dtype == np.float32
    np.testing.assert_array_equal(restored, original)
    scripted=native_replay_actions(row['replay_action'],{})
    assert scripted.dtype==np.float64
    assert component_arrays([row])['replay_actions'].dtype==np.float64
