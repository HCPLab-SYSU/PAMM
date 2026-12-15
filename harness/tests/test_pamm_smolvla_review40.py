from pathlib import Path
import json
import fcntl
import os
import subprocess
import sys

from pamm_harness.settings import REPO_ROOT, load


def test_parallel_smolvla_review_configuration():
    c = load('configs/experiments/pamm_smolvla_review40.yaml').run_config()
    pi = load('configs/experiments/pamm_pi05_review40.yaml').run_config()
    old = load('configs/experiments/pamm_smolvla_harness40.yaml').run_config()
    assert c.pamm['checkpoint'] == old.pamm['checkpoint']
    assert c.pamm['policy_config'] == 'smolvla'
    assert c.action_review['timeout_s'] == 90
    assert {k:v for k,v in c.action_review.items() if k!='timeout_s'} == {
        k:v for k,v in pi.action_review.items() if k!='timeout_s'}
    assert c.env_url != pi.env_url and c.vla_url != pi.vla_url
    assert Path(c.output_root).is_relative_to(REPO_ROOT)
    assert c.output_root != pi.output_root
    for key in ('catalogs', 'seed', 'chunk', 'metrics', 'spl', 'ne', 'export', 'video'):
        assert c.pamm[key] == pi.pamm[key]
    assert c.pamm["excluded_gpus_file"] is None


def test_direct_launcher_overrides_shared_editable_install(tmp_path):
    env = dict(os.environ)
    env.pop('PAMM_REVIEW_API_KEY', None)
    env['PYTHONPATH'] = str(tmp_path / 'other-checkout')
    result = subprocess.run([sys.executable,
        str(REPO_ROOT/'scripts/launch_smolvla_review40.py'), '--check-launch'],
        cwd=tmp_path, env=env, capture_output=True, text=True, check=True)
    row = json.loads(result.stdout)
    assert row['status'] == 'ready'
    assert row['project_root'] == row['child_project_root'] == str(REPO_ROOT)
    assert row['config'] == 'configs/experiments/pamm_smolvla_review40.yaml'


def test_timeout_smoke_retries_before_formal_run(tmp_path, monkeypatch):
    from scripts import launch_smolvla_review40 as launch
    from dataclasses import replace
    cfg=replace(load('configs/experiments/pamm_smolvla_review40.yaml').run_config(), output_root=str(tmp_path))
    (tmp_path/'external_source_sha256.json').write_text('{}')
    calls=[]
    monkeypatch.setattr(launch, 'scene_rows', lambda cfg: list(range(40)))
    def fake_run(config, conditions, indices=None, steps=None):
        calls.append((config.output_root, indices, steps))
        if indices is None:
            assert len(calls)==3
            return
        directory=Path(config.output_root)
        episode=directory/'20_harness'
        log=episode/'attempt_01/planner/harness.jsonl'
        log.parent.mkdir(parents=True)
        timeout=len(calls)==1
        log.write_text((json.dumps({'kind':'action_review','fallback':timeout,'error':'ReadTimeout' if timeout else None})+'\n')*(2 if timeout else 1))
        (episode/'report.json').write_text(json.dumps({'attempt':1,'policy_calls':12,'action_review_enabled':True,
            'action_review_calls':12,'action_review_adjustments':0,'action_review_fallbacks':2 if timeout else 0,'action_review_seconds':30.}))
        (directory/'artifact_audit.json').write_text(json.dumps({'status':'passed','completed':1}))
    monkeypatch.setattr(launch, 'run', fake_run)
    monkeypatch.setattr(launch.subprocess, 'run', lambda *a, **k: None)
    launch.worker(cfg, tmp_path)
    assert calls[0][0]!=calls[1][0]
    assert [c[1] for c in calls]==[[20],[20],None]
    assert json.loads((tmp_path/'review_smoke_gate.json').read_text())['fallbacks']==0
    assert [a['gate'] for a in json.loads((tmp_path/'review_smoke_attempts.json').read_text())]==['failed','passed']


def test_smoke_gate_records_valid_rate_and_rejects_auth_failure(tmp_path):
    import pytest
    from scripts.launch_smolvla_review40 import smoke_gate
    log=tmp_path/'20_harness/attempt_01/planner/harness.jsonl'
    log.parent.mkdir(parents=True)
    (tmp_path/'artifact_audit.json').write_text(json.dumps({'status':'passed','completed':1}))
    (tmp_path/'20_harness/report.json').write_text(json.dumps({'attempt':1,'policy_calls':12,
        'action_review_enabled':True,'action_review_calls':12,'action_review_adjustments':4,
        'action_review_fallbacks':1,'action_review_seconds':214.}))
    log.write_text(json.dumps({'kind':'action_review','fallback':True,'error':'JSONDecodeError'})+'\n')
    assert smoke_gate(tmp_path)['valid_response_rate']==11/12
    log.write_text(json.dumps({'kind':'action_review','fallback':True,'error':'HTTP 401'})+'\n')
    with pytest.raises(RuntimeError,match='persistent API error'):smoke_gate(tmp_path)
