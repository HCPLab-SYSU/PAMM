import json
from pathlib import Path
import tempfile
import unittest
from pamm.nas_archive import stage, verify_and_publish, verify, checked_path


class NasArchiveTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.source, self.nas = root/'local', root/'nas'
        self.source.mkdir()
        (self.source/'manifest.json').write_text(json.dumps(dict(job_id='job1', status='completed')))
        (self.source/'trajectory.npz').write_bytes(b'raw evidence')

    def test_only_independent_read_publishes_and_local_is_retained(self):
        row = stage(self.source, self.nas, 'batch', machine='host1')
        pending = Path(row['directory'])
        self.assertFalse((pending/'COMPLETE.json').exists())
        with self.assertRaisesRegex(ValueError, 'independent host'):
            verify_and_publish(pending, machine='host1')
        result = verify_and_publish(pending, machine='host2')
        self.assertTrue((Path(result['directory'])/'COMPLETE.json').exists())
        self.assertTrue((self.source/'trajectory.npz').exists())
        self.assertEqual(stage(self.source, self.nas, 'batch', machine='host1')['status'], 'archived')

    def test_corrupt_copy_never_publishes(self):
        row = stage(self.source, self.nas, 'batch', machine='host1')
        pending = Path(row['directory'])
        (pending/'job/trajectory.npz').write_bytes(b'corrupted')
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            verify_and_publish(pending, machine='host2')
        self.assertFalse((pending/'COMPLETE.json').exists())

    def test_active_results_and_overwrite_are_rejected(self):
        (self.source/'manifest.json').write_text(json.dumps(dict(job_id='job1', status='running')))
        with self.assertRaisesRegex(ValueError, 'active'):
            stage(self.source, self.nas, 'batch', machine='host1')

    def test_archive_cannot_reference_outside_files(self):
        with self.assertRaisesRegex(ValueError, 'Invalid archive member'):
            checked_path(self.nas, '../elsewhere')
