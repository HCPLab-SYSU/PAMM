import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
import numpy as np
import pytest

from pamm_harness.planner.pamm_config import normalize_weights
from pamm_harness.planner.tools.pamm_memory import ReferenceMemory
from pamm_harness.planner.tools.pamm_client import PolicyClient, pack, unpack
from pamm_harness.planner.tools.pamm_tools import Harness
from pamm_harness.planner.tools.ablation import ReviewScheduler
from pamm_harness.environment.pamm import PAMMEnvironment
from pamm_harness.settings import EXPERIMENTS_DIR, SettingsError, load


@pytest.mark.parametrize('profile', sorted(EXPERIMENTS_DIR.glob('*.yaml')), ids=lambda path: path.stem)
def test_experiment_profile(profile, monkeypatch):
    monkeypatch.delenv('PAMM_SITE_CONFIG', raising=False)
    settings = load(profile)
    cfg = settings.run_config()
    assert cfg.pamm['seed'] == settings.section('evaluation')['seed']
    assert cfg.vla_url == settings.section('vla')['url']
    assert cfg.output_root == settings.section('output')['dir']


def test_site_config_rejects_unknown_keys(tmp_path, monkeypatch):
    overlay = tmp_path / 'site.yaml'
    overlay.write_text('vla:\n  seed: 42\n')
    monkeypatch.setenv('PAMM_SITE_CONFIG', str(overlay))
    with pytest.raises(SettingsError, match='unknown vla key'):
        load(EXPERIMENTS_DIR / 'pamm.yaml')


def obs(step=0, xy=0., grip=0., episode='episode-A'):
    state = np.zeros(20,np.float32); state[8]=xy; state[7]=grip
    return {'image':np.zeros((224,224,3),np.uint8),'wrist_image':np.ones((224,224,3),np.uint8),
            'state':state,'step':np.array(step),'version':np.array(step),'done':np.array(False),
            'episode_id':np.array(episode),'observation_id':np.array(f'{episode}:{step}')}

@pytest.mark.parametrize('value',[{}, {'F':-1},{'F':float('nan')},{'F':True},{'X':1},{'F':'1'}])
def test_reject_invalid_weight(value):
    with pytest.raises(ValueError): normalize_weights(value)

def test_optional_weight_and_explicit_strength():
    assert normalize_weights(None) is None
    assert normalize_weights({'F':2,'S':1}) == {'F':2/3,'C':0,'G':0,'S':1/3}

def test_source_fingerprint_ignores_transfer_metadata(tmp_path,monkeypatch):
    from pamm_harness.planner import pamm_runner
    monkeypatch.setattr(pamm_runner,'REPO_ROOT',tmp_path)
    (tmp_path/'pamm_harness').mkdir()
    code=tmp_path/'pamm_harness/module.py'; code.write_text('value = 1\n')
    before=pamm_runner.source_digest()
    (tmp_path/'pamm_harness/._module.py').write_bytes(b'macOS metadata')
    assert pamm_runner.source_digest()==before
    code.write_text('value = 2\n')
    assert pamm_runner.source_digest()!=before

def test_replay_respects_live_evaluation_writer(tmp_path,monkeypatch):
    import fcntl
    from pamm_harness.environment import pamm_replay
    monkeypatch.setattr(pamm_replay,'REPO_ROOT',tmp_path)
    with (tmp_path/'evaluation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError): pamm_replay.replay(None,None,None)

def test_resume_preserves_failed_attempt_and_opens_next(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from pamm_harness.planner import pamm_runner as runner
    out=tmp_path/'outputs'; old=out/'00_baseline/attempt_01'; old.mkdir(parents=True)
    (old.parent/'report.json').write_text(json.dumps({'status':'infrastructure_error'}))
    row={'id':'test','config':{'expected_initial_state_id':'fixed'}}
    cfg=SimpleNamespace(output_root=str(out),pamm={'max_attempts':1,'seed':42},to_dict=lambda:{})
    monkeypatch.setattr(runner,'REPO_ROOT',tmp_path)
    monkeypatch.setattr(runner,'scene_rows',lambda cfg:[row])
    monkeypatch.setattr(runner,'preflight',lambda cfg,**kwargs:{})
    monkeypatch.setattr(runner,'policy_service',lambda cfg:(None,{},0,None))
    monkeypatch.setattr(runner,'summarize',lambda out:{'completed':1})
    seen=[]
    def attempt(cfg,row,condition,directory,*args):
        seen.append(directory.name)
        return {'status':'completed','condition':condition,'success':False,'steps':0}
    monkeypatch.setattr(runner,'one_attempt',attempt)
    assert runner.run(cfg,conditions=('baseline',))=={'completed':1}
    assert old.exists() and seen==['attempt_02']

def test_planner_observation_only_is_task_outcome(tmp_path,monkeypatch):
    from pamm_harness.planner import pamm_runner as runner
    from pamm_harness.planner.config import RunConfig
    from pamm_harness.planner.runner import SessionOutcome
    class Runtime:
        def prepare(self,cfg):pass
        async def run(self,context,sink):
            assert 'Control budget: 14000' in context.briefing
            sink.emit('tool_use',{'id':'1','name':'mcp__env__observe_forward','input':{}})
            sink.emit('tool_result',{'tool_use_id':'1','texts':['{}']})
            return SessionOutcome(turns=1,subtype='success')
    monkeypatch.setattr(runner,'CodexPlannerRuntime',Runtime)
    cfg=RunConfig(condition='pamm',pamm={'chunk':10})
    result=runner._run_harness_in_process(cfg,FakeEnv(),'Tidy the counter','Group by function',tmp_path)
    assert result['policy_calls']==0
    assert result['tool_calls']=={'observe_forward':1}

def test_worker_provides_public_environment_client(tmp_path,monkeypatch):
    from pamm_harness.planner import pamm_worker
    spec=tmp_path/'worker.json'
    spec.write_text(json.dumps({'directory':str(tmp_path),'config':{'env_url':'http://127.0.0.1:5976'},
                               'task':'Tidy','preference':'Group similar objects'}))
    monkeypatch.setattr('sys.argv',['worker','--spec',str(spec)])
    connected=[]
    def client(url):
        connected.append(url)
        return FakeEnv()
    def run(config,environment,task,preference,directory):
        return {'control_budget':environment.health()['max_steps']}
    monkeypatch.setattr(pamm_worker,'EnvironmentClient',client)
    monkeypatch.setattr(pamm_worker,'_run_harness_in_process',run)
    pamm_worker.main()
    assert connected==['http://127.0.0.1:5976']
    assert json.loads((tmp_path/'planner_result.json').read_text())=={'metrics':{'control_budget':14000}}

def test_stable_places_and_recorded_edges():
    memory=ReferenceMemory()
    for index in range(20):
        memory.observe(str(index),obs(xy=index*.1)['state'],{'front':'front.png','wrist':'wrist.png'})
    old = [(n['id'],n['xy'].copy()) for n in memory.places]
    for index in reversed(range(20)):
        memory.observe(str(index+20),obs(xy=index*.1)['state'],{'front':'front.png','wrist':'wrist.png'})
    assert old == [(n['id'],n['xy']) for n in memory.places]
    assert memory.edges
    assert all(e['arc_m']>0 and len(e['span'])==2 for e in memory.edges.values())

def test_identity_motion_occlusion_and_relation_revision():
    memory=ReferenceMemory()
    memory.observe('a',obs()['state'],{'front':'before.png','wrist':'wrist.png'})
    node=memory.annotate_node('object','cup','red cup','a',bbox=[.1,.2,.3,.4])
    key=node['id']
    memory.annotate_relation(key,'robot','held_by','gripper surrounds cup','visual','a')
    memory.observe('b',obs(xy=.2)['state'],{'front':'after.png','wrist':'wrist2.png'})
    assert memory.nodes[key]['verification_status']=='pending'
    memory.annotate_node('object','cup','same cup after transport','b',key,location_description='on shelf')
    memory.annotate_relation(key,'robot','held_by','cup was released','visual','b',False)
    assert len(memory.nodes[key]['history'])==2
    assert memory.nodes[key]['observation_xy']==pytest.approx([.2,0])
    assert 'xy' not in memory.nodes[key]
    memory.annotate_node('object','cup','hidden behind bowl','b',key,visibility='occluded')
    assert memory.nodes[key]['last_seen']['visibility']=='observed'
    assert memory.nodes[key]['verification_status']=='pending'
    relation=next(iter(memory.relations.values()))
    assert not relation['active'] and len(relation['history'])==2
    assert ReferenceMemory().nodes.keys()=={'robot'}

def test_visual_evidence_is_observed_and_bbox_valid():
    m=ReferenceMemory(); m.observe('a',obs()['state'],{'front':'a.png'})
    with pytest.raises(ValueError): m.annotate_node('object','cup','cup','invented')
    with pytest.raises(ValueError): m.annotate_node('object','cup','cup','a',bbox=[.5,.4,.2,.1])
    n=m.annotate_node('object','cup','cup','a')
    with pytest.raises(ValueError): m.annotate_relation(n['id'],'robot','held_by','cup','visual','invented')

class FakeEnv:
    def __init__(self,grip_at=None,blocked=False):
        self.n=0; self.grip_at=grip_at; self.blocked=blocked; self.commands=[]
    def observe(self):
        result=obs(self.n,0 if self.blocked else self.n*.001,.04 if self.grip_at and self.n>=self.grip_at else 0)
        return result
    def health(self):
        return {'max_steps':14000}
    def step(self,actions,version,command):
        assert version==self.n
        assert command not in self.commands
        self.commands.append(command); self.n+=len(actions)
        return self.observe()

class FakePolicy:
    def __init__(self): self.prompts=[]
    def act(self,observation,prompt):
        self.prompts.append(prompt)
        result=np.zeros((10,12),np.float32); result[:,11]=1
        return result,.001

def test_review_handoff_replanning_and_actual_prompt(tmp_path):
    env=FakeEnv(); policy=FakePolicy(); h=Harness(env,policy,tmp_path,'Tidy kitchen',review_every=16)
    first=json.loads(h.execute('Pick the red cup')[0])
    assert env.n==160 and first['handoff']=='scheduled'
    generation=h.scheduler.generation
    second=h.execute('Place the red cup on the shelf',max_chunks=2)
    assert env.n==180 and h.scheduler.generation>generation
    assert 'Place the red cup' in policy.prompts[-1]
    assert len([x for x in second if not isinstance(x,str)])==6
    assert h.scheduler.interruptions==1

def test_budget_visible_in_observation_and_after_replanning(tmp_path):
    env=FakeEnv(); h=Harness(env,FakePolicy(),tmp_path,'Tidy kitchen')
    observed=json.loads(h.observe('front')[0])
    assert observed['control_budget']==14000 and observed['remaining_control_steps']==14000
    first=json.loads(h.execute('Approach the cup',max_chunks=3)[0])
    second=json.loads(h.execute('Continue approaching the cup',max_chunks=2)[0])
    assert first['remaining_control_steps']==13970 and first['control_steps_this_segment']==30
    assert second['remaining_control_steps']==13950 and second['control_steps_this_segment']==20

@pytest.mark.parametrize('kwargs,expected',[({'grip_at':10},'gripper_change'),({'blocked':True},'stalled')])
def test_early_review(tmp_path,kwargs,expected):
    env=FakeEnv(**kwargs); h=Harness(env,FakePolicy(),tmp_path,'Tidy kitchen')
    result=json.loads(h.execute('Pick the cup')[0])
    assert result['handoff']==expected and env.n<=20

@pytest.mark.parametrize('axis',['yaw','torso','gripper'])
def test_moving_proprioception_does_not_trigger_stall(tmp_path,axis):
    class MovingEnv(FakeEnv):
        def observe(self):
            result=super().observe(); state=result['state']
            if axis=='yaw': state[10:12]=[np.cos(self.n*.01),np.sin(self.n*.01)]
            elif axis=='torso': state[12]=self.n*.001
            else: state[7]=self.n*.0004
            return result
    env=MovingEnv(blocked=True); h=Harness(env,FakePolicy(),tmp_path,'Tidy kitchen')
    result=json.loads(h.execute('Continue current motion')[0])
    assert result['handoff']=='scheduled' and env.n==160

def test_stale_grant_and_failed_inference():
    s=ReviewScheduler(2); grant=s.begin('pick'); s.correction()
    with pytest.raises(RuntimeError): s.commit(grant)
    s.fail()
    with pytest.raises(RuntimeError): s.begin('place')

def test_environment_public_observation_boundary():
    env=PAMMEnvironment.__new__(PAMMEnvironment)
    env.observation={**obs(),'target':'S','objects':{'secret_object':'secret_home'}}
    env.control_steps=0; env.done=False; env.episode_id='random'
    env.info={'scores':{'F':1},'objects':{'secret_object':{}}}
    public=env.public_observation()
    assert set(public)=={'image','wrist_image','state','step','version','done','episode_id','observation_id','trajectory_states'}
    assert public['state'].shape==(20,)

@pytest.mark.parametrize('policy_name',['pi05','groot','smolvla'])
def test_http_contract_and_reset_for_all_adapters(policy_name):
    seen=[]
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200); self.end_headers()
            self.wfile.write(json.dumps(dict(model=policy_name,horizon=10,state_dim=20,action_dim=12,cameras=2)).encode())
        def do_POST(self):
            body=self.rfile.read(int(self.headers['Content-Length']))
            self.send_response(200); self.end_headers()
            if self.path=='/reset': self.wfile.write(body); return
            packet=unpack(body); seen.append(packet)
            self.wfile.write(pack(actions=np.zeros((10,12),np.float32),inference_seconds=.1))
        def log_message(self,*args): pass
    server=HTTPServer(('127.0.0.1',0),Handler)
    worker=threading.Thread(target=server.serve_forever,daemon=True); worker.start()
    try:
        client=PolicyClient(f'http://127.0.0.1:{server.server_port}')
        assert client.metadata()['horizon']==10
        assert client.reset(42)=={'seed':42}
        actions,_=client.act(obs(),'Pick the red cup')
        assert actions.shape==(10,12)
        assert set(seen[0])=={'observation/image','observation/wrist_image','observation/state','prompt'}
        assert seen[0]['prompt'].item()=='Pick the red cup'
    finally:
        server.shutdown(); server.server_close(); worker.join()
