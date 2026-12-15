import io
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pytest
from pamm.batch_workers import available_memory
from pamm.storage_budget import BudgetWriter, StorageBudget


def test_screen_workers_inherit_or_override_gpu_settings(tmp_path, monkeypatch):
    from collection.scripts import screen_rooms_v2 as screen

    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '2,4')
    monkeypatch.setenv('MUJOCO_EGL_DEVICE_ID', '2')
    monkeypatch.setattr('sys.argv', ['screen_rooms_v2', '--root', str(tmp_path), '--registry', 'registry.json'])
    with patch.object(screen, 'run') as run:
        screen.main()
    (tmp_path / 'result.json').write_text('{}')
    for gpu, expected in [(run.call_args.args[0].gpus[0], ('2,4', '2')), ('0', ('0', '0'))]:
        with patch.object(screen.subprocess, 'Popen') as spawn:
            screen.run_worker({'evidence': tmp_path}, gpu, timeout=1)
        env = spawn.call_args.kwargs['env']
        assert (env['CUDA_VISIBLE_DEVICES'], env['MUJOCO_EGL_DEVICE_ID']) == expected


def test_container_memory_is_not_host_memory():
    def read(path,*args,**kwargs):
        values={'/proc/meminfo':'MemAvailable: 1000000000 kB\n',
                '/sys/fs/cgroup/memory.max':str(110*1024**3),
                '/sys/fs/cgroup/memory.current':str(95*1024**3)}
        if str(path) not in values: raise FileNotFoundError(path)
        return values[str(path)]
    with patch.object(Path,'read_text',read):
        assert available_memory()==15*1024**3


def test_budget_writer_retains_readable_ordinary_npz(tmp_path,monkeypatch):
    monkeypatch.setenv('COLLECT_JOB_STORAGE_BYTES',str(1024**2))
    data=np.arange(100)
    path=tmp_path/'trial.npz'
    with path.open('wb') as stream:
        np.savez_compressed(BudgetWriter(stream,tmp_path),data=data)
    with np.load(path) as z:
        np.testing.assert_array_equal(z['data'],data)
    monkeypatch.setenv('COLLECT_JOB_STORAGE_BYTES','2')
    with pytest.raises(StorageBudget):
        BudgetWriter(io.BytesIO(),tmp_path).write(b'oversize')
