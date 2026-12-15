import tempfile
import unittest
from pathlib import Path
from pamm.job_lifecycle import owner_status
from pamm.durable_log import DurableLog


class LifecycleTest(unittest.TestCase):
    def test_reboot_pid_reuse_and_foreign_host_never_look_alive(self):
        owner=dict(schema='mm-worker/1',machine='a',boot='b',pid=3,start_ticks='20')
        self.assertEqual(owner_status(owner,dict(machine='a',boot='c')),'interrupted_host_reboot')
        self.assertEqual(owner_status(owner,dict(machine='other',boot='b')),'unknown_remote_host')
        self.assertEqual(owner_status(owner,owner,lambda pid:dict(start_ticks='21')),'interrupted_pid_reuse')
        self.assertEqual(owner_status(owner,owner,lambda pid:dict(start_ticks=None)),'interrupted_process_exit')
        self.assertEqual(owner_status(owner,owner,lambda pid:dict(start_ticks='20',process_state='S')),'running')

    def test_log_survives_exception_and_restores_console(self):
        import io
        from contextlib import redirect_stdout
        with tempfile.TemporaryDirectory() as root, redirect_stdout(io.StringIO()) as console:
            with self.assertRaises(RuntimeError), DurableLog(Path(root)/'run.log'):
                print('before failure')
                raise RuntimeError('stop')
            print('outside')
            self.assertEqual((Path(root)/'run.log').read_text(),'before failure\n')
            self.assertEqual(console.getvalue(),'before failure\noutside\n')
