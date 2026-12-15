"""Action review over a local HTTP service."""
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from test_pamm import FakeEnv, FakePolicy, obs
from pamm_harness.environment.pamm import PAMMEnvironment
from pamm_harness.planner.config import RunConfig
from pamm_harness.planner.runner import mcp_launch
from pamm_harness.planner import pamm_runner as runner
from pamm_harness.planner.tools.pamm_action_review import (
    ActionReviewer, DEFAULTS, PROMPT, adjusted_actions, memory_context, review_metrics, validate_config)
from pamm_harness.planner.tools.pamm_memory import ReferenceMemory
from pamm_harness.planner.tools.pamm_tools import Harness
from pamm_harness.settings import load
from scripts.audit_results import audit_action_reviews

META = dict(dimension=12, mode_index=11, frequency_hz=20, low=[-1.]*12, high=[1.]*12,
    splits={'right':[0,6],'right_gripper':[6,7],'base':[7,10],'torso':[10,11]},
    mode_description='>0 desired-goal/base hold; <=0 achieved-goal incremental',
    controllers={'right':{'input_type':'delta','input_ref_frame':'base','output_min':[-.05]*6,'output_max':[.05]*6}})


@pytest.fixture
def http_review(monkeypatch):
    state = SimpleNamespace(requests=[], reply={'decision':'pass','reason':'The candidate follows the target direction.'}, code=200, delay=0., callback=None)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def do_POST(self):
            body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            state.requests.append({'body':body,'headers':dict(self.headers),'path':self.path})
            reply=state.callback(body) if state.callback else state.reply
            time.sleep(state.delay)
            payload={'choices':[{'message':{'content':json.dumps(reply,ensure_ascii=False)}}]}
            try:
                self.send_response(state.code); self.send_header('Content-Type','application/json'); self.end_headers()
                self.wfile.write(json.dumps(payload).encode())
            except (BrokenPipeError,ConnectionResetError): pass
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=lambda:server.serve_forever(poll_interval=.01),daemon=True); thread.start()
    monkeypatch.setenv('PAMM_REVIEW_API_KEY','review-only-test-secret')
    monkeypatch.setenv('OPENAI_API_KEY','planner-unrelated-test-secret')
    for key in ('HTTP_PROXY','HTTPS_PROXY','ALL_PROXY'): monkeypatch.setenv(key,'http://127.0.0.1:1')
    monkeypatch.setenv('NO_PROXY','')
    state.config={**DEFAULTS,'enabled':True,'base_url':f'http://127.0.0.1:{server.server_port}/v1','model':'test-vision'}
    yield state
    server.shutdown();server.server_close();thread.join()


def event_rows(path):
    return [json.loads(line) for line in (path/'harness.jsonl').read_text().splitlines()]


class ReviewEnv(FakeEnv):
    def __init__(self,**kw): super().__init__(**kw); self.actions=[]
    def health(self): return {**super().health(),'action_metadata':META}
    def step(self,actions,version,command):
        self.actions.append(actions.copy())
        return super().step(actions,version,command)


def test_disabled_preserves_actions_and_makes_no_client(tmp_path,monkeypatch):
    monkeypatch.setattr('pamm_harness.planner.tools.pamm_tools.ActionReviewer',lambda *a:pytest.fail('Reviewer initialized'))
    env=ReviewEnv();h=Harness(env,FakePolicy(),tmp_path,'Tidy',review_config={'enabled':False})
    h.execute('Pick up the cup',max_chunks=1)
    np.testing.assert_array_equal(env.actions[0],FakePolicy().act(obs(),'')[0])
    assert review_metrics(event_rows(tmp_path))==dict(action_review_enabled=False,action_review_calls=0,
        action_review_adjustments=0,action_review_fallbacks=0,action_review_seconds=0)


def test_http_pass_context_independent_auth_and_audit(http_review,tmp_path):
    env=ReviewEnv();h=Harness(env,FakePolicy(),tmp_path,'Tidy the counter.',review_config=http_review.config,
        preference='Maintain the grasp and prioritize a safe placement.',weights={'S':1.})
    h.execute('Place the red cup on the shelf',max_chunks=2)
    request=http_review.requests[0]
    assert request['path']=='/v1/chat/completions'
    assert request['headers']['Authorization']=='Bearer review-only-test-secret'
    body=request['body']; assert body['model']=='test-vision' and 'max_rotation_delta' in body['messages'][0]['content']
    content=body['messages'][1]['content']; ctx=json.loads(content[0]['text'])
    assert ctx['task']=='Tidy the counter.' and ctx['preference']=='Maintain the grasp and prioritize a safe placement.' and ctx['weights']=={'S':1.}
    assert ctx['active_instruction']=='Place the red cup on the shelf'
    assert ctx['previous_motion'] is None and ctx['state']==obs()['state'].tolist()
    assert ctx['action_spec']==META and ctx['state_spec']['finger_distance_m']==7
    assert ctx['max_delta']==.15 and ctx['max_rotation_delta']==.5 and ctx['rotation_indices']==[3,4,5,9]
    assert len(ctx['candidate_actions'])==10 and all(len(a)==12 for a in ctx['candidate_actions'])
    assert [c['text'] for c in content[1:] if c['type']=='text']==['front','wrist']
    assert all(c['image_url']['url'].startswith('data:image/png;base64,') for c in content if c['type']=='image_url')
    second=json.loads(http_review.requests[1]['body']['messages'][1]['content'][0]['text'])
    assert second['previous_motion']['start_step']==0 and second['previous_motion']['end_step']==10
    assert second['previous_motion']['base_path_m']==pytest.approx(.01)
    for actions in env.actions: np.testing.assert_array_equal(actions,FakePolicy().act(obs(),'')[0])
    events=event_rows(tmp_path); failures=[]
    audit_action_reviews(events,http_review.config,lambda ok,name:failures.append(name) if not ok else None)
    assert not failures
    stats=review_metrics(events,True)
    assert stats['action_review_calls']==2 and stats['action_review_adjustments']==stats['action_review_fallbacks']==0
    assert stats['action_review_seconds']>0
    assert 'test-secret' not in (tmp_path/'harness.jsonl').read_text()
    assert 'base64' not in (tmp_path/'harness.jsonl').read_text()
    events[1]['submitted_actions'][0][0]=.8
    audit_action_reviews(events,http_review.config,lambda ok,name:failures.append(name) if not ok else None)
    assert 'review_action_alignment' in failures


def test_adjust_all_dimensions_limits_and_native_discrete(http_review,tmp_path):
    def response(body):
        raw=json.loads(body['messages'][1]['content'][0]['text'])['candidate_actions']
        proposed=np.asarray(raw)+.9;proposed[:,[6,11]]=-1;proposed[-1,11]=1
        return {'decision':'adjust','reason':'The gripper is close to the target. Maintain the grasp and reduce rotation.','actions':proposed.tolist()}
    http_review.callback=response
    env=ReviewEnv();h=Harness(env,FakePolicy(),tmp_path,'Tidy',review_config=http_review.config)
    result=json.loads(h.execute('Grasp the cup',max_chunks=3)[0])
    assert result['handoff']=='mode_change' and len(env.actions)==1
    cont=[*range(6),7,8,9,10]
    np.testing.assert_allclose(env.actions[0][:,[0,1,2,7,8,10]],.15)
    np.testing.assert_allclose(env.actions[0][:,[3,4,5,9]],.5)
    assert (env.actions[0][:,6]==-1).all() and env.actions[0][-1,11]==1
    assert (env.actions[0][:-1,11]==-1).all()
    events=event_rows(tmp_path); failures=[]
    audit_action_reviews(events,http_review.config,lambda ok,name:failures.append(name) if not ok else None)
    assert not failures and review_metrics(events,True)['action_review_adjustments']==1
    raw=np.full((1,12),2,np.float32); proposed=np.full((1,12),-.9);proposed[:,[6,11]]=1
    corrected=adjusted_actions(raw,proposed.tolist(),META,.05)
    np.testing.assert_allclose(corrected[:,cont],.95)
    assert np.max(corrected)<=1


@pytest.mark.parametrize('bad',[None,{}, {'decision':'other','reason':'x'}, {'decision':'pass'},
    {'decision':'pass','reason':' '}, {'decision':'pass','reason':'x','actions':[]}, {'decision':'adjust','reason':'x','actions':[[0.]*11]},
    {'decision':'adjust','reason':'x','actions':[[0.]*12]*10}])
def test_invalid_response_falls_back(http_review,bad):
    http_review.reply=bad; reviewer=ActionReviewer(http_review.config,META)
    raw=FakePolicy().act(obs(),'')[0]; accepted,record=reviewer.review(obs(),raw,{})
    np.testing.assert_array_equal(accepted,raw)
    assert record['fallback'] and record['decision']=='pass' and record['submitted_actions']==raw.tolist()
    reviewer.close()


@pytest.mark.parametrize('value',[True,'0',None,float('nan'),float('inf')])
def test_invalid_numeric_component_falls_back(http_review,value):
    proposed=FakePolicy().act(obs(),'')[0].tolist()
    for row in proposed: row[6]=1
    proposed[0][0]=value
    http_review.reply={'decision':'adjust','reason':'x','actions':proposed}
    reviewer=ActionReviewer(http_review.config,META)
    raw=FakePolicy().act(obs(),'')[0];accepted,record=reviewer.review(obs(),raw,{})
    np.testing.assert_array_equal(accepted,raw);assert record['fallback']
    reviewer.close()


@pytest.mark.parametrize('mode',['timeout','http','malformed'])
def test_transport_failures_keep_original(http_review,mode,monkeypatch):
    cfg={**http_review.config,'timeout_s':.02}
    reviewer=ActionReviewer(cfg,META)
    if mode=='timeout': http_review.delay=.1
    elif mode=='http': http_review.code=503
    else:
        class Response:
            status_code=200
            def json(self): raise ValueError('body includes a credential')
        monkeypatch.setattr(reviewer.session,'post',lambda *a,**kw:Response())
    raw=FakePolicy().act(obs(),'')[0];accepted,record=reviewer.review(obs(),raw,{})
    np.testing.assert_array_equal(accepted,raw);assert record['fallback']
    assert 'credential' not in json.dumps(record) and record['elapsed_seconds']>=0
    reviewer.close()


def test_generation_change_during_http_prevents_submission(http_review,tmp_path):
    env=ReviewEnv();h=Harness(env,FakePolicy(),tmp_path,'Tidy',review_config=http_review.config)
    # A correction invalidates this grant while its independent HTTP request is in flight.
    http_review.callback=lambda body:(setattr(h.scheduler,'generation',h.scheduler.generation+1) or
                                      {'decision':'pass','reason':'The direction matches.'})
    with pytest.raises(RuntimeError,match='Stale execution grant'): h.execute('Pick cup',max_chunks=1)
    assert not env.commands and not env.actions
    assert [e['kind'] for e in event_rows(tmp_path)]==['segment_start','action_review','execution_error']


def test_memory_recent_support_pending_hold_and_coordinates():
    m=ReferenceMemory();frame={'front':'front.png','wrist':'wrist.png'}
    for step in range(10):
        oid=f'episode:{step}';m.observe(oid,obs(xy=step)['state'],frame)
        n=m.annotate_node('object',f'cup {step}','visible',oid,location_description='on the shelf')
        m.annotate_relation(n['id'],'robot','held_by','gripper encloses handle','visual',oid)
    m.observe('episode:10',obs()['state'],frame)
    shelf=m.annotate_node('container','shelf','support surface','episode:10')
    m.annotate_relation(n['id'],shelf['id'],'on','cup bottom rests on shelf','visual','episode:10')
    m.annotate_relation(n['id'],shelf['id'],'in','inside shelf recess','inference','episode:10')
    m.annotate_relation(n['id'],'robot','same_category','irrelevant','inference','episode:10')
    ctx=memory_context(m.snapshot())
    assert len(ctx['relations'])==8
    assert [r['relation'] for r in ctx['relations'][:2]]==['on','in']
    held=next(r for r in ctx['relations'] if r['relation']=='held_by')
    assert held['verification_status']=='pending' and held['evidence_kind']=='visual'
    cup=next(x for x in ctx['nodes'] if x['id']==n['id'])
    assert cup['name']=='cup 9' and cup['visibility']=='observed' and cup['verification_status']=='pending'
    assert cup['object_location']['description']=='on the shelf'
    assert 'observation_xy' not in cup and 'robot observation positions' in ctx['coordinate_semantics']
    m.annotate_relation(n['id'],'robot','held_by','released','visual','episode:10',False)
    assert not any(r['source']==n['id'] and r['relation']=='held_by' for r in memory_context(m.snapshot())['relations'])


def test_loop_summary_and_new_episode_history(http_review,tmp_path):
    class LoopEnv(ReviewEnv):
        def observe(self):
            result=obs(self.n);result['state'][10]=1;return result
        def step(self,actions,version,command):
            result=super().step(actions,version,command)
            states=np.repeat(result['state'][None],4,axis=0)
            states[:,8:10]=[[1,0],[1,1],[0,1],[0,0]]
            for state,angle in zip(states,[math.pi/2,math.pi,-math.pi/2,0]):
                state[10:12]=[math.cos(angle),math.sin(angle)]
            result['trajectory_states']=states;return result
    h=Harness(LoopEnv(),FakePolicy(),tmp_path/'a','Tidy',review_config=http_review.config)
    h.execute('Approach cup',max_chunks=1);h.execute(max_chunks=1)
    ctx=json.loads(http_review.requests[1]['body']['messages'][1]['content'][0]['text'])
    motion=ctx['previous_motion']
    assert motion['base_path_m']==4 and motion['base_displacement_m']==0
    assert motion['base_turn_rad']==pytest.approx(2*math.pi) and motion['gripper_delta']==0
    fresh=Harness(ReviewEnv(),FakePolicy(),tmp_path/'b','Tidy',review_config=http_review.config)
    fresh.execute('Approach cup',max_chunks=1)
    ctx=json.loads(http_review.requests[-1]['body']['messages'][1]['content'][0]['text'])
    assert ctx['previous_motion'] is None


def test_config_fingerprint_worker_and_secret_forwarding(http_review):
    cfg=load('configs/experiments/pamm.yaml').run_config()
    assert cfg.action_review==DEFAULTS
    enabled=replace(cfg,action_review=http_review.config)
    assert runner.digest(cfg.to_dict())!=runner.digest(enabled.to_dict())
    worker=replace(enabled,pamm={'chunk':10})
    assert RunConfig(**worker.to_dict()).action_review==http_review.config
    launch=mcp_launch({'PAMM_CONDITION':'pamm','PAMM_ACTION_REVIEW':json.dumps(http_review.config)})
    assert launch['env_vars']==['PAMM_REVIEW_API_KEY'] and 'test-secret' not in json.dumps(launch)
    assert 'env_vars' not in mcp_launch({'PAMM_CONDITION':'pamm'})
    example=load('configs/experiments/pamm_action_review.yaml').run_config()
    assert example.action_review['enabled'] and example.output_root.endswith('/pamm_action_review')


@pytest.mark.parametrize('config',[{'timeout_s':0},{'max_delta':float('nan')},{'max_delta':2},{'enabled':'true'},
    {'api_key_env':'KEY=secret'},{'base_url':'https://user:secret@example.com/v1'},{'unknown':1},
    {'enabled':True,'base_url':'http://localhost','model':''},
    *({'max_rotation_delta':v} for v in (True,'0.5',-.1,float('nan'),float('inf'),2.01))])
def test_config_rejects_invalid_values(config):
    with pytest.raises(ValueError): validate_config(config)


def test_baseline_has_zero_reviews_and_ignores_missing_key(tmp_path,monkeypatch):
    monkeypatch.delenv('PAMM_REVIEW_API_KEY',raising=False)
    cfg=SimpleNamespace(pamm={k:str(tmp_path) for k in ('eval_root','helper_root','checkpoint','sim_python','policy_python')},
        action_review={**DEFAULTS,'enabled':True,'base_url':'http://127.0.0.1:1/v1','model':'vision'})
    monkeypatch.setattr(runner,'scene_rows',lambda cfg:[]);monkeypatch.setattr(runner,'gpu_inventory',lambda:[])
    monkeypatch.setattr('pamm_harness.planner.tools.pamm_tools.ActionReviewer',lambda *a:pytest.fail('baseline review'))
    runner.preflight(cfg,with_planner=False)
    with pytest.raises(ValueError,match='PAMM_REVIEW_API_KEY'): runner.preflight(cfg,with_planner=True)
    class EndEnv(ReviewEnv):
        def observe(self):
            result=super().observe(); result['done']=np.array(self.n>=20); return result
    env=EndEnv();result=runner.baseline(FakePolicy(),env,'Tidy',42,tmp_path,10)
    assert result['policy_calls']==2 and env.n==20 and not (tmp_path/'harness.jsonl').exists()


def test_metadata_allowlist_exports_controller_scaling():
    environment=PAMMEnvironment.__new__(PAMMEnvironment)
    environment.metadata={**META,'object_truth':'private'}
    controller=SimpleNamespace(input_type='delta',input_ref_frame='base',output_min=np.array([-.05]*6),
                               output_max=np.array([.05]*6),object_truth='private')
    environment.env=SimpleNamespace(env=SimpleNamespace(robots=[SimpleNamespace(part_controllers={
        k:controller for k in ('right','base','torso')})]))
    metadata=environment.public_action_metadata()
    assert 'object_truth' not in json.dumps(metadata)
    assert metadata['controllers']['right']['output_max']==[.05]*6
    assert metadata['controllers']['right']['input_ref_frame']=='base'


def test_explicit_proxy_and_distinct_auth(http_review):
    config={**http_review.config,'base_url':'http://review-provider.invalid/v1',
            'proxy_url':http_review.config['base_url'].removesuffix('/v1')}
    reviewer=ActionReviewer(config,META)
    _,record=reviewer.review(obs(),FakePolicy().act(obs(),'')[0],{})
    assert not record['fallback'] and not reviewer.session.trust_env
    assert http_review.requests[0]['path']=='http://review-provider.invalid/v1/chat/completions'
    assert http_review.requests[0]['headers']['Authorization']=='Bearer review-only-test-secret'
    reviewer.close()


def test_review_holds_single_writer_lock(http_review,tmp_path):
    entered=threading.Event();release=threading.Event();errors=[]
    def response(body):
        entered.set();assert release.wait(3)
        return {'decision':'pass','reason':'The direction matches.'}
    http_review.callback=response
    h=Harness(ReviewEnv(),FakePolicy(),tmp_path,'Tidy',review_config=http_review.config)
    def run():
        try:h.execute('Approach cup',max_chunks=1)
        except Exception as exc:errors.append(exc)
    worker=threading.Thread(target=run);worker.start()
    try:
        assert entered.wait(2)
        assert not h.scheduler.lock.acquire(blocking=False)
        assert not h.env.commands
    finally:release.set();worker.join(timeout=3)
    assert not worker.is_alive() and not errors and len(h.env.commands)==1


def test_review_only_remaining_controls(http_review,tmp_path):
    class TailEnv(ReviewEnv):
        def health(self):return {**super().health(),'max_steps':3}
        def step(self,*args):
            result=super().step(*args);result['done']=np.array(True);return result
    h=Harness(TailEnv(),FakePolicy(),tmp_path,'Tidy',review_config=http_review.config)
    h.execute('Approach cup',max_chunks=1)
    ctx=json.loads(http_review.requests[0]['body']['messages'][1]['content'][0]['text'])
    assert len(ctx['candidate_actions'])==len(h.env.actions[0])==3


def test_runtime_receives_review_config_and_natural_language(http_review,tmp_path,monkeypatch):
    from pamm_harness.planner.runner import SessionOutcome
    from pamm_harness.planner.runtimes.codex import runtime_config
    class Runtime:
        def prepare(self,cfg):pass
        async def run(self,context,sink):
            assert json.loads(context.mcp_env['PAMM_ACTION_REVIEW'])==http_review.config
            assert context.mcp_env['PAMM_PREFERENCE']=='Prioritize safety.'
            assert json.loads(context.mcp_env['PAMM_PREFERENCE_WEIGHTS'])=={'S':1.}
            server=runtime_config(context)['mcp_servers']['env']
            assert server['env_vars']==['PAMM_REVIEW_API_KEY']
            assert 'test-secret' not in json.dumps(server)
            sink.emit('tool_use',{'id':'1','name':'mcp__env__observe_forward','input':{}})
            sink.emit('tool_result',{'tool_use_id':'1','texts':['{}']})
            return SessionOutcome(turns=1,subtype='success')
    monkeypatch.setattr(runner,'CodexPlannerRuntime',Runtime)
    cfg=RunConfig(condition='pamm',pamm={'chunk':10},action_review=http_review.config,preference_weights={'S':1.})
    runner._run_harness_in_process(cfg,ReviewEnv(),'Tidy','Prioritize safety.',tmp_path)
    assert not http_review.requests  # Observation-only session performs no action review.


@pytest.mark.parametrize('condition',['baseline','harness'])
def test_attempt_reports_actual_review_metrics(http_review,tmp_path,monkeypatch,condition):
    class EndEnv(ReviewEnv):
        def health(self):return {**super().health(),'task':'Tidy'}
        def observe(self):
            result=super().observe();result['done']=np.array(self.n>=20);return result
        def finalize(self):return {'steps':self.n,'success':False}
    env=EndEnv();policy=FakePolicy();policy.reset=lambda seed:None
    cfg=RunConfig(env_url='http://127.0.0.1:0',action_review=http_review.config,
        pamm={'eval_root':'unused','helper_root':'unused','chunk':10})
    monkeypatch.setattr(runner,'REPO_ROOT',tmp_path)
    monkeypatch.setattr(runner,'launch',lambda *a:SimpleNamespace(pid=0))
    monkeypatch.setattr(runner,'stop',lambda p:None)
    monkeypatch.setattr(runner,'wait_ready',lambda health,p:health())
    monkeypatch.setattr(runner,'EnvironmentClient',lambda url:env)
    def episode(cfg,task,preference,out):
        h=Harness(env,policy,out/'planner',task,review_config=cfg.action_review,preference=preference)
        h.execute('Approach cup',max_chunks=2)
        return {'policy_calls':h.call_count}
    monkeypatch.setattr(runner,'harness_episode',episode)
    row={'id':'test','config':{'n_tidy':4,'target':'S','expected_initial_state_id':'test-state'}}
    out=tmp_path/'attempt'
    result=runner.one_attempt(cfg,row,condition,out,0,policy)
    assert result['status']=='completed' and result['steps']==20
    assert result['action_review_enabled']==(condition=='harness')
    assert result['action_review_calls']==len(http_review.requests)==(2 if condition=='harness' else 0)
    assert result['action_review_adjustments']==result['action_review_fallbacks']==0
    assert json.loads((out/'report.json').read_text())['action_review_seconds']==result['action_review_seconds']


def test_uniform_limit_preserves_request_actions_and_audit(http_review,tmp_path):
    config={**http_review.config,'max_delta':.05}
    config.pop('max_rotation_delta')
    proposed=np.full((10,12),.9);proposed[:,[6,11]]=-1
    http_review.reply={'decision':'adjust','reason':'Adjust the motion to the observed target position.','actions':proposed.tolist()}
    h=Harness(ReviewEnv(),FakePolicy(),tmp_path,'Tidy',review_config=config)
    h.execute('Approach cup',max_chunks=1)
    request=http_review.requests[0]['body']
    assert request['messages'][0]['content']==PROMPT
    context=json.loads(request['messages'][1]['content'][0]['text'])
    assert 'max_rotation_delta' not in context and 'rotation_indices' not in context
    assert validate_config(config)['max_rotation_delta'] is None
    np.testing.assert_allclose(h.env.actions[0][:,[0,1,2,3,4,5,7,8,9,10]],.05)
    failures=[]
    audit_action_reviews(event_rows(tmp_path),config,lambda ok,name:failures.append(name) if not ok else None)
    assert not failures


def test_rotations_can_reverse_direction_and_respect_native_bounds():
    raw=np.full((2,12),.2,dtype=np.float32);raw[1]=-.2
    proposed=np.full((2,12),-2.);proposed[1]=2.;proposed[:,[6,11]]=[[-1,1],[1,-1]]
    adjusted=adjusted_actions(raw,proposed.tolist(),META,.15,.5)
    np.testing.assert_allclose(adjusted[0,[3,4,5,9]],-.3,atol=1e-7)
    np.testing.assert_allclose(adjusted[1,[3,4,5,9]],.3,atol=1e-7)
    np.testing.assert_allclose(adjusted[0,[0,1,2,7,8,10]],.05,atol=1e-7)
    np.testing.assert_allclose(adjusted[1,[0,1,2,7,8,10]],-.05,atol=1e-7)
    np.testing.assert_array_equal(adjusted[:,[6,11]],proposed[:,[6,11]])
    full=adjusted_actions(raw,proposed.tolist(),META,.15,2.)
    np.testing.assert_array_equal(full[0,[3,4,5,9]],-1)
    np.testing.assert_array_equal(full[1,[3,4,5,9]],1)
    zero=adjusted_actions(raw,proposed.tolist(),META,.15,0.)
    np.testing.assert_array_equal(zero[:,[3,4,5,9]],raw[:,[3,4,5,9]])
    raw[0]=.95;raw[1]=-.95;proposed[0]=2.;proposed[1]=-2.;proposed[:,[6,11]]=[[-1,1],[1,-1]]
    bounded=adjusted_actions(raw,proposed.tolist(),META,.15,.5)
    assert bounded.min()==-1 and bounded.max()==1
    np.testing.assert_array_equal(bounded[0,[0,1,2,3,4,5,7,8,9,10]],1)
    np.testing.assert_array_equal(bounded[1,[0,1,2,3,4,5,7,8,9,10]],-1)


def test_rotation_limit_reaches_config_fingerprint_and_audit(http_review,tmp_path):
    config={**http_review.config,'max_delta':.1,'max_rotation_delta':.3}
    cfg=RunConfig(action_review=config)
    assert runner.digest(cfg.to_dict())!=runner.digest(replace(cfg,action_review={**config,'max_rotation_delta':.5}).to_dict())
    assert validate_config({})['max_rotation_delta']==.5
    assert validate_config({'max_rotation_delta':None})['max_rotation_delta'] is None
    h=Harness(ReviewEnv(),FakePolicy(),tmp_path,'Tidy',review_config=config)
    h.execute('Approach cup',max_chunks=1)
    events=event_rows(tmp_path)
    review=next(e for e in events if e['kind']=='action_review')
    assert review['context']['max_rotation_delta']==.3
    review['context']['max_rotation_delta']=.5
    failures=[]
    audit_action_reviews(events,config,lambda ok,name:failures.append(name) if not ok else None)
    assert 'review_limits_match_config' in failures
