import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from pamm.expert_data import ExpertRecorder


class StepBoundaryTest(unittest.TestCase):
    def test_boundary_captures_interstep_change_and_ignores_preview(self):
        world = [0.]
        def step(action):
            world[0] += float(action[0])
        env = SimpleNamespace(step=step)
        ctrl = SimpleNamespace(on_step=None)
        reader = SimpleNamespace(raw_components=lambda: {})
        def checkpoint(_ctrl):
            return dict(state=np.array([world[0]]), controller=str(world[0]), state_spec=1)
        from pamm.object_travel import ObjectTravel
        def travel(control, names):
            return ObjectTravel(control, names, position_reader=lambda: np.array([world[0], 0.]))
        with patch('pamm.object_travel.ObjectTravel', side_effect=travel), \
             patch.object(ExpertRecorder, '_obs', lambda self: {'state': np.array([world[0]])}), \
             patch('pamm.replay_state.snapshot', checkpoint), \
             patch('pamm.replay_state.model_manifest', return_value={}):
            rec = ExpertRecorder(env, reader, ctrl)
            world[0] = 2.
            env.step(np.array([1.]))
            ctrl.on_step(np.array([1.]))
            row = rec.transitions[0]
            self.assertEqual(row['replay_before']['state'][0], 0.)
            self.assertEqual(row['replay_step_before']['state'][0], 2.)
            self.assertEqual(row['replay_after']['state'][0], 3.)
            self.assertEqual(row['obs']['state'][0], 2.)
            self.assertEqual(row['next_obs']['state'][0], 3.)
            self.assertEqual(row['object_travel']['distance'], 1.)
            ctrl.on_step = None
            env.step(np.array([1.]))
            self.assertIsNone(rec._step_replay)
            self.assertEqual(len(rec.transitions), 1)
