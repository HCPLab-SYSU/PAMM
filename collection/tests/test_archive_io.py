import tempfile
import json
from pathlib import Path
import unittest
import numpy as np
from pamm.archive_io import array_row, array_rows, save_checkpoint, load_checkpoint, write_from_chunks


class ArchiveRowTest(unittest.TestCase):
    def test_rows_match_full_load_including_unicode_and_negative_index(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'trajectory.npz'
            states=np.arange(60,dtype=np.float64).reshape(5,12)
            controls=np.array(['状态'+str(i) for i in range(5)])
            np.savez_compressed(path,replay_states=states,replay_controller=controls,replay_state_spec=1)
            np.testing.assert_array_equal(array_row(path,'replay_states',-1),states[-1])
            self.assertEqual(str(array_row(path,'replay_controller',2)),controls[2])
            np.testing.assert_array_equal(list(array_rows(path,'replay_states',1,3)),states[1:4])
            self.assertEqual([str(r) for r in array_rows(path,'replay_controller',-2)],list(controls[-2:]))
            self.assertEqual(list(array_rows(path,'replay_controller',5,0)),[])
            with self.assertRaises(IndexError):
                list(array_rows(path,'replay_controller',4,2))
            before=load_checkpoint(Path(root))
            save_checkpoint(Path(root),before)
            after=load_checkpoint(Path(root))
            np.testing.assert_array_equal(before['state'],after['state'])
            self.assertEqual(before['controller'],after['controller'])

    def test_finalizing_chunks_preserves_unicode_pixels_and_unique_boundaries(self):
        with tempfile.TemporaryDirectory() as root:
            root=Path(root)
            states=np.arange(60,dtype=np.float64).reshape(5,12)
            text=['a','b','这里是较长的控制器状态','d','e']
            pixels=np.arange(4*3*2*3,dtype=np.uint8).reshape(4,3,2,3)
            chunks=[]
            for start,stop in [(0,1),(1,4)]:
                path=root/f'{start}.npz'
                np.savez_compressed(path,replay_states=states[start:stop+1],
                    replay_controller=np.array(text[start:stop+1]),image=pixels[start:stop],
                    replay_state_spec=1,state=states[start:stop],next_state=states[start+1:stop+1])
                chunks.append(dict(start=start,stop=stop,path=path))
            (root/'partial_checkpoint.json').write_text(json.dumps(dict(frames=4,
                chunks=[dict(c,path=c['path'].name) for c in chunks])))
            np.testing.assert_array_equal(load_checkpoint(root,3)['state'],states[3])
            self.assertEqual(load_checkpoint(root,2)['controller'],text[2])
            np.testing.assert_array_equal(load_checkpoint(root)['state'],states[-1])
            write_from_chunks(root/'final.npz',chunks,dict(n_tidy=4))
            with np.load(root/'final.npz',allow_pickle=False) as z:
                np.testing.assert_array_equal(z['replay_states'],states)
                self.assertEqual(list(z['replay_controller']),text)
                np.testing.assert_array_equal(z['image'],pixels)
                np.testing.assert_array_equal(z['next_state'],states[1:])
                self.assertEqual(int(z['n_tidy']),4)
            with self.assertRaises(ValueError):
                write_from_chunks(root/'bad.npz',[chunks[1]],{})


def test_deduplicated_replay_step_columns_resolve_transparently(tmp_path):
    import numpy as np
    from pamm.interactive_env import write_npz, dedupe_replay_steps
    from pamm.archive_io import array_rows
    states = np.arange(12, dtype=float).reshape(6, 2)
    controllers = np.array(['c%d' % i for i in range(6)])
    step_states, step_controllers = states[:-1].copy(), controllers[:-1].copy()
    step_states[2] += 100.
    step_controllers[2] = 'restored'
    arrays = dict(replay_states=states, replay_controller=controllers,
                  replay_step_states=step_states, replay_step_controller=step_controllers)
    dedupe_replay_steps(arrays)
    assert 'replay_step_states' not in arrays and list(arrays['replay_step_states_rows']) == [2]
    path = tmp_path / 'x.npz'
    with path.open('wb') as stream:
        write_npz(stream, arrays)
    assert np.array_equal(np.stack(list(array_rows(path, 'replay_step_states'))), step_states)
    assert [str(r) for r in array_rows(path, 'replay_step_controller', 1, 3)] == list(step_controllers[1:4])
