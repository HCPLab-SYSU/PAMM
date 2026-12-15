"""Replay recorded native actions from the same fixed scene, checking state agreement."""
from pathlib import Path
import fcntl
import json
import numpy as np
from pamm_harness.planner.pamm_runner import dump, launch, stop, wait_ready, select_gpu, REPO_ROOT
from pamm_harness.planner.tools.pamm_client import EnvironmentClient
from urllib.parse import urlsplit

def replay(cfg, attempt, output):
    with (REPO_ROOT/'evaluation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return _replay(cfg,attempt,output)

def _replay(cfg, attempt, output):
    if not attempt:
        raise ValueError('--attempt is required')
    attempt = Path(attempt); out = Path(output)
    if out.exists() and any(out.iterdir()):
        raise ValueError('Replay output must be an empty directory')
    out.mkdir(parents=True,exist_ok=True)
    row = json.loads((attempt/'evaluator/request.json').read_text())
    records = [json.loads(line) for line in (attempt/'evaluator/control_trace.jsonl').read_text().splitlines()]
    dump(out/'request.json',row)
    args = ['--row',out/'request.json','--out',out,'--eval-root',cfg.pamm['eval_root'],
            '--helper-root',cfg.pamm['helper_root'],'--port',urlsplit(cfg.env_url).port,
            '--steps',len(records)]
    process = launch(cfg,'pamm_harness.environment.pamm',args,out/'replay.log','sim',select_gpu(cfg))
    env = EnvironmentClient(cfg.env_url); maximum = 0.; count = 0
    try:
        wait_ready(env.health,process)
        obs = env.observe()
        for start in range(0,len(records),10):
            group = records[start:start+10]
            obs = env.step(np.asarray([r['executed_action'] for r in group],np.float32),
                           int(obs['version']),f'replay-{start}')
            for predicted,actual in zip(group,obs['trajectory_states']):
                maximum = max(maximum,float(np.max(np.abs(actual-np.asarray(predicted['state'])))))
                count += 1
        result = env.finalize()
        result.update(replayed_steps=count,max_state_absolute_error=maximum,source=str(attempt))
        dump(out/'replay_report.json',result)
        return {'replayed_steps':count,'max_state_absolute_error':maximum,'video':str(out/'rollout.mp4')}
    finally:
        stop(process)
