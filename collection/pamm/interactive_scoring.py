"""Bounded CPU-only post-export preference scoring; recordings remain immutable."""
import asyncio
import contextlib
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

from .collection_schedule import atomic_manifest
from .job_lifecycle import process_identity


def available_memory_gib():
    if not Path("/proc/meminfo").is_file():
        import psutil
        return psutil.virtual_memory().available / 1024**3
    values = {}
    with open('/proc/meminfo') as stream:
        for line in stream:
            name, value = line.split(':',1)
            values[name] = int(value.strip().split()[0]) * 1024
    available = values.get('MemAvailable',values.get('MemFree',0))
    # Respect a container limit as well as the host's apparent free RAM.
    maximum = Path('/sys/fs/cgroup/memory.max')
    current = Path('/sys/fs/cgroup/memory.current')
    if maximum.exists() and current.exists():
        cap = maximum.read_text().strip()
        if cap != 'max':
            available = min(available,max(0,int(cap)-int(current.read_text().strip())))
    return available / 1024**3


def digest(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024**2),b''):result.update(block)
    return result.hexdigest()


class ScoringQueue:
    def __init__(self, output, notify, *, slots=1, timeout=300., min_ram_gib=20., nas_root=None, can_start=None):
        if timeout < 1:
            raise ValueError("Scoring timeout must be positive")
        if slots not in (0,1):
            raise ValueError('Post-export exact scoring supports zero or one worker')
        self.root=Path(output)/'_score_jobs';self.root.mkdir(parents=True,exist_ok=True)
        self.notify=notify;self.slots=slots;self.timeout=timeout;self.min_ram_gib=min_ram_gib;self.nas_root=nas_root
        self.can_start = can_start or (lambda: True)
        self.queue=asyncio.Queue(maxsize=256);self.records={};self.task=None;self.stopping=False;self.process=None
        for path in self.root.glob('*/request.json'):
            row=json.loads(path.read_text())
            if row.get('status') in ('pending','running'):
                row['status']='ownership_unknown';row['reason']='service_restarted; inspect recorded worker identity'
                atomic_manifest(path,row)
            self.records[row['job_id']]=row

    def start(self):
        self.task=asyncio.create_task(self._loop())

    async def submit(self, session_id, exported):
        job_id=exported['job_id']
        if job_id in self.records:return
        if not isinstance(job_id,str) or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in job_id):
            raise ValueError('Invalid scoring identity')
        source=Path(exported['directory']).resolve()
        from .human_disposition import excluded
        metadata = json.loads((source / 'manifest.json').read_text())
        if excluded(metadata):
            directory=self.root/job_id;directory.mkdir(exist_ok=False)
            row=dict(schema='mm-human-scoring-job/1',job_id=job_id,session_id=session_id,
                source=str(source), status='skipped',reason='abandoned_or_disposition_unknown',
                output=str(directory/'score.json'),created_at=time.time())
            self.records[job_id]=row;atomic_manifest(directory/'request.json',row)
            await self.notify(session_id,dict(row))
            return
        directory=self.root/job_id;directory.mkdir(exist_ok=False)
        row=dict(schema='mm-human-scoring-job/1',job_id=job_id,session_id=session_id,
            source=str(source),source_manifest_sha256=digest(source/'manifest.json'),
            status='pending' if self.slots else 'disabled',output=str(directory/'score.json'),created_at=time.time())
        self.records[job_id]=row;atomic_manifest(directory/'request.json',row)
        await self.notify(session_id,dict(row))
        if self.slots:
            try:self.queue.put_nowait(job_id)
            except asyncio.QueueFull:
                row.update(status='deferred',reason='bounded_score_queue_full')
                atomic_manifest(directory/'request.json',row)
                await self.notify(session_id,dict(row))

    async def _loop(self):
        while not self.stopping:
            try:job_id=await asyncio.wait_for(self.queue.get(),timeout=.25)
            except asyncio.TimeoutError:continue
            row=self.records[job_id]
            while (available_memory_gib()<self.min_ram_gib or not self.can_start()) and not self.stopping:
                await asyncio.sleep(1.)
            if self.stopping:return
            from .human_disposition import excluded
            if excluded(json.loads((Path(row['source'])/'manifest.json').read_text())):
                row.update(status='skipped',reason='session_abandoned')
                atomic_manifest(self.root/row['job_id']/'request.json',row)
                await self.notify(row['session_id'],dict(row))
                continue
            await self._run(row)

    async def _run(self,row):
        directory=self.root/row['job_id'];source=Path(row['source'])
        process=None
        try:
            if digest(source/'manifest.json')!=row['source_manifest_sha256']:
                raise ValueError('Source manifest changed after score request')
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='',MUJOCO_GL='disable',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
            env.pop('MUJOCO_EGL_DEVICE_ID',None);env.pop('PYOPENGL_PLATFORM',None)
            with (directory/'worker.log').open('ab') as log:
                process=await asyncio.create_subprocess_exec(sys.executable,'-u','-m','scripts.score_interactive_export',
                    '--source',str(source),'--output',row['output'],'--timeout',str(int(self.timeout)),
                    stdout=log,stderr=log,env=env,start_new_session=True)
                self.process=process
                identity = process_identity(process.pid)
                row.update(status='running', pid=process.pid, proc_start_ticks=identity['start_ticks'], started_at=time.time())
                atomic_manifest(directory/'request.json',row);await self.notify(row['session_id'],dict(row))
                try:
                    await asyncio.wait_for(process.wait(),timeout=self.timeout+15.)
                except asyncio.TimeoutError:
                    os.killpg(process.pid,signal.SIGTERM)
                    try:await asyncio.wait_for(process.wait(),timeout=5.)
                    except asyncio.TimeoutError:
                        os.killpg(process.pid,signal.SIGKILL);await process.wait()
                    row.update(status='timeout',reason='bounded_worker_wallclock_expired')
            report_path=Path(row['output'])
            if report_path.is_file():
                report=json.loads(report_path.read_text())
                binding=report.get('source',{})
                if binding.get('manifest_sha256')!=row['source_manifest_sha256'] or binding.get('job_id')!=row['job_id']:
                    raise ValueError('Offline score source binding mismatch')
                row.update(status=report['status'],report=report)
            elif row['status']!='timeout':
                row.update(status='failed',reason=f'worker_exit_{process.returncode}_without_score')
            if digest(source/'manifest.json')!=row['source_manifest_sha256']:
                raise ValueError('Source changed during scoring')
        except Exception as exc:
            row.update(status='failed',reason=f'{type(exc).__name__}: {exc}')
        finally:
            if process is not None and process.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid,signal.SIGTERM)
                try:await asyncio.wait_for(process.wait(),timeout=5.)
                except asyncio.TimeoutError:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(process.pid,signal.SIGKILL)
                    await process.wait()
            self.process=None
            row['ended_at']=time.time()
            atomic_manifest(directory/'request.json',row)
            archive_manifest=dict(schema='mm-human-scoring-job/1',job_id='score_'+row['job_id'],status='completed',
                score_status=row['status'],source_job_id=row['job_id'],source_manifest_sha256=row['source_manifest_sha256'])
            atomic_manifest(directory/'manifest.json',archive_manifest)
            from .human_disposition import excluded
            if self.nas_root and not excluded(json.loads((source/'manifest.json').read_text())):
                from .nas_archive import stage
                try:
                    archive=await asyncio.to_thread(stage,directory,self.nas_root,'human_interactive_scores')
                except Exception as exc:
                    archive=dict(status='error',error=str(exc),local_retained=True)
                # Receipt lives outside immutable archived source directory.
                atomic_manifest(self.root/(row['job_id']+'_archive.json'),archive)
                row['archive']=archive
            await self.notify(row['session_id'],dict(row))

    async def close(self):
        self.stopping=True
        if self.task:
            await self.task
