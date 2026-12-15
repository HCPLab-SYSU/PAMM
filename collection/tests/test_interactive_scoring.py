import asyncio
import json
import os
from pathlib import Path

from pamm.interactive_scoring import ScoringQueue,digest,available_memory_gib


def source(tmp_path):
    path=tmp_path/'source';path.mkdir()
    (path/'manifest.json').write_text(json.dumps({'job_id':'job01','success':False}))
    return path


def test_queue_dedup_cpu_only_bound_result_and_immutable_source(tmp_path,monkeypatch):
    src=source(tmp_path);original=(src/'manifest.json').read_bytes();notifications=[]
    async def notify(session,row):notifications.append((session,row))
    async def launch(*cmd,**kwargs):
        assert kwargs['env']['CUDA_VISIBLE_DEVICES']==''
        assert kwargs['env']['MUJOCO_GL']=='disable'
        assert kwargs['start_new_session']
        destination=Path(cmd[cmd.index('--output')+1])
        destination.write_text(json.dumps(dict(status='completed',source={'job_id':'job01','manifest_sha256':digest(src/'manifest.json')},metrics={'paper':{'PS':.5}})))
        class Process:
            pid=os.getpid();returncode=0
            async def wait(self):return 0
        return Process()
    monkeypatch.setattr(asyncio,'create_subprocess_exec',launch)
    async def scenario():
        queue=ScoringQueue(tmp_path,notify)
        exported={'job_id':'job01','directory':str(src)}
        await queue.submit('s',exported);await queue.submit('s',exported)
        assert queue.queue.qsize()==1
        await queue._run(queue.records['job01'])
        assert queue.records['job01']['status']=='completed'
        assert notifications[-1][1]['report']['metrics']['paper']['PS']==.5
        assert (src/'manifest.json').read_bytes()==original
        assert json.loads((tmp_path/'_score_jobs/job01/manifest.json').read_text())['source_manifest_sha256']==digest(src/'manifest.json')
    asyncio.run(scenario())


def test_restart_never_duplicates_uncertain_score_worker(tmp_path):
    src=source(tmp_path)
    async def notify(*args):pass
    async def scenario():
        queue=ScoringQueue(tmp_path,notify)
        await queue.submit('s',dict(job_id='job01',directory=str(src)))
        restarted=ScoringQueue(tmp_path,notify)
        assert restarted.records['job01']['status']=='ownership_unknown'
        assert restarted.queue.empty()
        await restarted.submit('s',dict(job_id='job01',directory=str(src)))
        assert restarted.queue.empty()
    asyncio.run(scenario())


def test_memory_measurement_nonnegative():
    assert available_memory_gib()>=0


def test_abandoned_export_skip_is_durable_and_fail_closed(tmp_path):
    src=source(tmp_path)
    disposition=tmp_path/'disposition.json'
    disposition.write_text(json.dumps(dict(session_id='s',abandoned=True)))
    (src/'manifest.json').write_text(json.dumps(dict(job_id='job01',human_source=dict(
        session_id='s',abandoned=False,disposition_path=str(disposition)))))
    async def notify(*args):pass
    async def scenario():
        queue=ScoringQueue(tmp_path,notify)
        await queue.submit('s',dict(job_id='job01',directory=str(src)))
        assert queue.records['job01']['status']=='skipped' and queue.queue.empty()
        restarted=ScoringQueue(tmp_path,notify)
        assert restarted.records['job01']['status']=='skipped'
        disposition.write_text('corrupt')
        from pamm.quality_tiers import tiers
        assert not tiers(json.loads((src/'manifest.json').read_text()))['raw']
    asyncio.run(scenario())
