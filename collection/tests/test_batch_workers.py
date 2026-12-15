import copy
import unittest
from unittest.mock import patch
from pamm.batch_workers import assigned_requests, ramp_gate, local_queue, gpu_sample
from pamm.collection_contract import manifest_digest


class BatchWorkersTest(unittest.TestCase):
    def batch(self):
        request = dict(worker_machine='a', phase='diagnostic', target='F', execution={})
        result = dict(schema='mm-concurrent-batch/1', requests=[request])
        result['sha256'] = manifest_digest(result)
        return result

    def test_host_binding_and_duplicate_physical_attempt(self):
        batch = self.batch()
        with patch('pamm.batch_workers.validate_execution') as validate:
            self.assertEqual(len(assigned_requests(batch, 'a')), 1)
            validate.assert_called_once()
            with self.assertRaisesRegex(ValueError, 'No work'):
                assigned_requests(batch, 'b')
            batch['requests'].append(dict(batch['requests'][0], worker_machine='b'))
            batch['sha256'] = manifest_digest({k:v for k,v in batch.items() if k!='sha256'})
            with self.assertRaisesRegex(ValueError, 'multiple hosts'):
                assigned_requests(batch, 'a')

    def test_digest_and_nas_sqlite_rejected(self):
        batch = self.batch()
        batch['requests'][0]['target'] = 'C'
        with self.assertRaisesRegex(ValueError, 'digest'):
            assigned_requests(batch, 'a')
        with patch('pathlib.Path.read_text', return_value='1 0 0:1 / /nas rw - cifs server rw'):
            with self.assertRaisesRegex(ValueError, 'local filesystem'):
                local_queue('/nas/batch/jobs.sqlite')

    def test_ramp_requires_full_observation_and_measured_gain(self):
        previous = dict(slots=4, seconds=1800, throughput=10)
        current = dict(slots=6, seconds=1800, throughput=11.5, min_available_memory_bytes=20*1024**3)
        self.assertTrue(ramp_gate(previous, current)['accepted'])
        for change in (dict(seconds=1799), dict(throughput=11.49), dict(gpu_errors=1),
                       dict(storage_errors=1), dict(new_timeout_errors=1),
                       dict(min_available_memory_bytes=19*1024**3)):
            self.assertFalse(ramp_gate(previous, dict(current, **change))['accepted'])

    def test_missing_or_unhealthy_gpu_is_not_ready(self):
        from types import SimpleNamespace
        with patch('subprocess.run', return_value=SimpleNamespace(stdout='0, 1, 100, 48000, 0\n')):
            self.assertIsNone(gpu_sample([0])['error'])
            self.assertIsNotNone(gpu_sample([1])['error'])
        with patch('subprocess.run', return_value=SimpleNamespace(stdout='0, 1, 100, 48000, 2\n')):
            self.assertEqual(gpu_sample([0])['error'], 'uncorrected_gpu_error')
