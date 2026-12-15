"""Regression checks for goal continuation, motion integration and selected evaluation."""
import asyncio
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_pamm import FakeEnv, FakePolicy, obs
from pamm_harness.planner.tools.pamm_tools import Harness, mcp
from pamm_harness.planner.pamm_plan import read_plan, select
from pamm_harness.planner import pamm_runner as runner


def test_continue_revise_and_new_episode(tmp_path):
    env, policy = FakeEnv(), FakePolicy()
    h = Harness(env, policy, tmp_path/'a', 'Tidy')
    with pytest.raises(ValueError): h.execute()
    assert not policy.prompts and not env.commands
    first = json.loads(h.execute('  Place the spoon in the sink  ')[0])
    grant = h.scheduler.generation
    for instruction in (None, ''):
        result = json.loads(h.execute(instruction)[0])
        assert result['active_instruction'] == first['active_instruction'] == 'Place the spoon in the sink'
    assert h.scheduler.generation > grant and h.scheduler.interruptions == 0
    assert len(set(policy.prompts)) == 1
    h.execute('Pick up the cup', max_chunks=1)
    assert h.scheduler.interruptions == 1 and policy.prompts[-1] == 'Tidy Current action: Pick up the cup'
    with pytest.raises(ValueError): h.execute('x'*701)
    assert h.active_instruction == 'Pick up the cup'
    fresh = Harness(FakeEnv(), policy, tmp_path/'b', 'Tidy')
    with pytest.raises(ValueError): fresh.execute()
    tools = asyncio.run(mcp.list_tools())
    tool = next(t for t in tools if t.name == 'act_by_instruction')
    assert 'instruction' not in tool.inputSchema.get('required', [])


def test_motion_integrates_intermediate_states_and_wraps_yaw(tmp_path):
    class LoopEnv(FakeEnv):
        def observe(self):
            result = obs(self.n)
            result['state'][10:12] = [math.cos(math.radians(179)), math.sin(math.radians(179))]
            return result
        def step(self, actions, version, command):
            super().step(actions, version, command)
            result = self.observe()
            states = np.repeat(result['state'][None], 4, axis=0)
            states[:,8] = [1, 1, 0, 0]
            states[:,9] = [0, 1, 1, 0]
            states[:,13] = [1, 2, 1, 0]
            for s, angle in zip(states, [-179, 179, -179, 179]):
                s[10:12] = [math.cos(math.radians(angle)), math.sin(math.radians(angle))]
            result['trajectory_states'] = states
            return result
    h = Harness(LoopEnv(), FakePolicy(), tmp_path, 'Tidy')
    first = json.loads(h.execute('Approach the spoon', max_chunks=2)[0])
    assert first['base_path_m'] == pytest.approx(8)
    assert first['eef_path_m'] == pytest.approx(8)
    assert first['base_turn_rad'] == pytest.approx(math.radians(16), abs=1e-6)
    assert first['base_displacement_m'] == 0
    second = json.loads(h.execute(max_chunks=1)[0])
    assert second['base_path_m'] == pytest.approx(4)  # Per segment, not cumulative episode distance.


def test_gpu_selection_uses_memory_usage_and_configured_preference(monkeypatch):
    inventory = [dict(index=i, memory_mib=used, utilization=0) for i, used in [(3, 600), (0, 200)]]
    monkeypatch.setattr(runner, 'gpu_inventory', lambda: inventory)
    assert runner.select_gpu(SimpleNamespace(pamm={})) == 0
    assert runner.select_gpu(SimpleNamespace(pamm={'gpu': 3})) == 3


def test_baseline_preflight_is_independent_of_planner(tmp_path, monkeypatch):
    cfg = SimpleNamespace(pamm={k:str(tmp_path) for k in ('eval_root','helper_root','checkpoint','sim_python','policy_python')})
    cfg.pamm.update(codex_bin='/missing/codex', planner_proxy_url='http://unreachable:1')
    monkeypatch.setattr(runner, 'scene_rows', lambda cfg: [])
    monkeypatch.setattr(runner, 'gpu_inventory', lambda: [])
    monkeypatch.setattr(runner, '_probe_mcp_tools', lambda cfg: pytest.fail('MCP was called'))
    monkeypatch.setattr(runner, 'probe_model', lambda cfg: pytest.fail('Planner was called'))
    assert 'planner' not in runner.preflight(cfg, with_planner=False)


@pytest.mark.parametrize('conditions,indices', [((),None),(('typo',),None),(('baseline',),[-1]),(('baseline',),[2]),(('baseline',),[])])
def test_invalid_selection(conditions, indices):
    with pytest.raises(ValueError): select(conditions, indices, 2)


def setup_run(tmp_path, monkeypatch):
    cfg = SimpleNamespace(output_root=str(tmp_path/'out'),pamm={'max_attempts':1,'seed':42},
                          to_dict=lambda: {'pamm': {'helper_root':str(tmp_path)}})
    monkeypatch.setattr(runner, 'REPO_ROOT', tmp_path)
    monkeypatch.setattr(runner, 'scene_rows', lambda cfg:[{'id':str(i),'config':{'expected_initial_state_id':str(i)}} for i in range(2)])
    probes=[];calls=[]
    monkeypatch.setattr(runner, 'preflight', lambda cfg,**kw: probes.append(kw) or {})
    monkeypatch.setattr(runner, 'policy_service', lambda cfg:(None,{},0,None))
    def attempt(cfg,row,condition,directory,*args):
        calls.append((row['id'],condition))
        return dict(status='completed',condition=condition,success=False,clean_success=False,steps=10,homes=0,objects=4)
    monkeypatch.setattr(runner, 'one_attempt', attempt)
    return cfg, probes, calls


def test_separate_joint_and_resume_selection(tmp_path,monkeypatch):
    cfg, probes, calls = setup_run(tmp_path,monkeypatch)
    summary=runner.run(cfg,('baseline',),[1])
    assert summary['expected']==1 and summary['completed']==1 and not summary['paired']
    assert probes==[{'with_planner':False}]
    old=(Path(cfg.output_root)/'01_baseline/report.json').read_bytes()
    summary=runner.run(cfg,('harness',),[1])
    assert summary['expected']==2 and summary['completed']==2 and len(summary['paired'])==1
    assert probes[-1]=={'with_planner':True}
    summary=runner.run(cfg,('baseline','harness'),[0,1])
    assert summary['expected']==4 and summary['completed']==4 and len(summary['paired'])==2
    assert len(calls)==4 and (Path(cfg.output_root)/'01_baseline/report.json').read_bytes()==old
    probe_count=len(probes)
    runner.run(cfg,('baseline','harness'))
    assert len(calls)==4 and len(probes)==probe_count  # Completed selection starts no services.
    (tmp_path/'pamm_harness').mkdir();(tmp_path/'pamm_harness/change.py').write_text('changed = True')
    with pytest.raises(RuntimeError,match='Resume configuration/source differs'):runner.run(cfg)
    import fcntl
    with (tmp_path/'evaluation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)


def test_harness_only_summary_and_implicit_plan(tmp_path,monkeypatch):
    cfg,probes,calls=setup_run(tmp_path,monkeypatch)
    summary=runner.run(cfg,('harness',))
    assert summary['expected_by_condition']=={'baseline':0,'harness':2}
    assert len(calls)==2 and all(c=='harness' for _,c in calls)
    assert not summary['paired']
    (Path(cfg.output_root)/'evaluation_plan.json').unlink()
    assert read_plan(cfg.output_root)=={'baseline':[0,1],'harness':[0,1]}


def test_paper_metrics_report(tmp_path, monkeypatch):
    import csv
    import runpy
    import sys

    (tmp_path / "manifest.json").write_text(json.dumps(dict(config=dict(pamm=dict(policy_config="test", checkpoint="run")))))
    (tmp_path / "evaluation_plan.json").write_text(json.dumps(dict(baseline=[0], harness=[])))
    episode = tmp_path / "00_baseline"
    episode.mkdir()
    scores = dict(PS=.7, PC=.3, normalized=dict(F=1., C=None, G=.7, S=.5))
    report = dict(status="completed", condition="baseline", request="fixture", target="G", objects=4, homes=4,
                  success=True, clean_success=True, base_travel_m=3., repeated_picks=0, severe_events=0,
                  metrics=dict(paper=scores, ISR=1., CSR=.75))
    (episode / "report.json").write_text(json.dumps(report))
    path = Path(__file__).resolve().parents[1] / "scripts" / "report_results.py"
    monkeypatch.setattr(sys, "argv", [str(path), "--out", str(tmp_path)])
    runpy.run_path(str(path), run_name="__main__")
    with (tmp_path / "results.csv").open() as stream:
        row, = csv.DictReader(stream)
    assert row["paper_PS"] == "0.7" and row["paper_PC"] == "0.3"
    assert row["paper_G"] == "0.7" and row["paper_C"] == ""
    assert "| baseline | 0.700 | 0.300 |" in (tmp_path / "RESULTS.md").read_text()
