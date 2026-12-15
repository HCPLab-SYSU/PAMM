import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from pamm.job_progress import JobProgress, WallTimeLimit, active_progress, motion_phase


class ProgressTest(unittest.TestCase):
    def test_preview_and_formal_steps_and_phase_cleanup(self):
        with tempfile.TemporaryDirectory() as root:
            ctrl = SimpleNamespace(env=SimpleNamespace(step=lambda action: action), on_step=None)
            with JobProgress(root, heartbeat_seconds=.02, stall_seconds=.03) as progress:
                progress.bind(ctrl)
                ctrl.env.step(0)
                ctrl.on_step = lambda action: None
                ctrl.env.step(0)
                @motion_phase
                def broken():
                    raise ValueError("expected")
                with self.assertRaises(ValueError):
                    broken()
                self.assertEqual(progress.stack, [])
                self.assertEqual((progress.preview_steps, progress.formal_steps), (1, 1))
                time.sleep(.08)
                self.assertTrue((Path(root)/"stalled_stacks.log").exists())
            self.assertIsNone(active_progress())
            self.assertTrue(json.loads((Path(root)/"progress.json").read_text())["finished"])

    def test_wall_limit_stops_before_next_physical_step(self):
        with tempfile.TemporaryDirectory() as root:
            stepped = []
            ctrl = SimpleNamespace(env=SimpleNamespace(step=lambda action: stepped.append(action)), on_step=None)
            with JobProgress(root, max_wall_seconds=.01) as progress:
                progress.bind(ctrl)
                time.sleep(.02)
                with self.assertRaises(WallTimeLimit):
                    ctrl.env.step(0)
                self.assertFalse(stepped)

    def test_checkpoint_keeps_disjoint_readable_chunks_after_failure(self):
        with tempfile.TemporaryDirectory() as root:
            recorder = SimpleNamespace(transitions=[], final_obs=None, observation_geometry='test_geometry/1')
            with JobProgress(root, chunk_frames=2) as progress, patch(
                    'pamm.replay_state.externalize_model', return_value={}):
                progress.attach(recorder, [], [])
                for index in range(3):
                    before = dict(state=np.full(20, index, dtype=np.float32))
                    after = dict(state=np.full(20, index+1, dtype=np.float32))
                    recorder.transitions.append(dict(obs=before, next_obs=after, action=np.zeros(12),
                        replay_model={}, reward_components=dict(F=0, C=0, S=0),
                        terminal_event=0))
                    recorder.final_obs = after
                    recorder.checkpoint_callback()
                progress.flush()
                manifest = json.loads((Path(root)/'partial_checkpoint.json').read_text())
                self.assertEqual([(r['start'], r['stop']) for r in manifest['chunks']], [(0, 2), (2, 3)])
                self.assertEqual(manifest['observation_geometry'], 'test_geometry/1')
                with np.load(Path(root)/manifest['chunks'][1]['path'], allow_pickle=False) as chunk:
                    np.testing.assert_array_equal(chunk['state'][0], np.full(20, 2))
                    np.testing.assert_array_equal(chunk['next_state'][0], np.full(20, 3))
                    self.assertEqual(str(chunk['observation_geometry']), 'test_geometry/1')


if __name__ == "__main__":
    unittest.main()
