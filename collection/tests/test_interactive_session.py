import copy
import json
from pathlib import Path

import numpy as np
import pytest

from pamm.interactive_session import InteractiveSession, public_guidance, STORAGE_PAUSE_WRITES, STORAGE_RESUME_WRITES


class FakeEnv:
    def __init__(self):
        self.actions=[]
        self.x=0.
        self._terminated=self._truncated=False
        self.replans=0
        self.calls=0
        self.closed=False

    @property
    def steps(self):return len(self.actions)

    def action_metadata(self):
        return dict(low=[-1.]*12,high=[1.]*12,neutral=[0.]*6+[-1.]+[0.]*5,
                    splits={'right':[0,6],'right_gripper':[6,7],'base':[7,10],'torso':[10,11]},mode_index=11)

    def checkpoint(self):
        return copy.deepcopy(dict(actions=self.actions,x=self.x,terminated=self._terminated,replans=self.replans))

    def restore(self,value):
        value=copy.deepcopy(value)
        self.actions=value['actions'];self.x=value['x'];self._terminated=value['terminated'];self.replans=value['replans']

    def step(self,action):
        self.calls+=1
        self.actions.append(np.array(action,copy=True));self.x+=float(action[0])
        return {},0.,self._terminated,self._truncated,{}

    def guidance(self):
        return dict(step=len(self.actions),target_preference='C',requested_action={'kind':'stage','obj':'o1'},
                    scores={'F':.1,'C':.7},quality={'normal_behavior':True},
                    objects=[{'name':'o1','home':'drawer','position':[0,1,2],'group':'utensil','held':False}],
                    map={'robot':{'xy':[self.x,0]},'planned_path':[[0,0],[1,0]],'actual_path':[[0,0]]})

    def replan(self):self.replans+=1

    def export(self,path):
        path=Path(path);path.mkdir(parents=True)
        np.save(path/'actions.npy',np.asarray(self.actions))
        manifest=dict(success=self._terminated,status='completed',steps=len(self.actions),x=self.x)
        (path/'manifest.json').write_text(json.dumps(manifest))
        return manifest

    def close(self):self.closed=True


@pytest.fixture
def fixture(tmp_path):
    clock=[100.]
    env=FakeEnv()
    core=InteractiveSession(env,tmp_path,clock=lambda:clock[0])
    return core,env,clock


def command(core,kind,**fields):
    return core.command('a',dict(type=kind,seq=core.last_seq+1,**fields))


def run(core,count,action=None):
    command(core,'step',count=count,action=action if action is not None else [0.]*12)
    for _ in range(count):assert core.tick()


def test_storage_wait_clears_motion_then_recovers_without_resume(fixture, monkeypatch):
    core, env, clock = fixture
    core.acquire('a')
    command(core, 'resume')
    core.action[0] = 1.
    pending = [STORAGE_PAUSE_WRITES]
    monkeypatch.setattr(core.journal, 'io_status', lambda:dict(pending_writes=pending[0],pending_bytes=0,error=None))
    assert not core.tick()
    assert not core.paused and core.status()['busy_reason'] == 'storage_backlog'
    assert core.action[0] == 0 and env.calls == 0
    pending[0] = STORAGE_RESUME_WRITES + 1
    assert not core.tick()
    pending[0] = 0
    assert core.tick() and env.calls == 1
    assert not core.status()['busy'] and env.actions[-1][0] == 0
    waited = [r for r in core.audit if r['event'] == 'storage_wait']
    assert len(waited) == 1 and waited[0]['pending_writes'] == STORAGE_PAUSE_WRITES
    pending[0] = STORAGE_PAUSE_WRITES
    assert not core.tick()
    command(core, 'pause', reason='operator_pause')
    pending[0] = 0
    assert not core.tick() and core.paused
    assert core.status()['pause_reason'] == 'operator_pause'


def test_storage_wait_never_resumes_after_lease_expiry(fixture, monkeypatch):
    core, env, clock = fixture
    core.acquire('a');command(core,'resume')
    pending=[STORAGE_PAUSE_WRITES]
    monkeypatch.setattr(core.journal,'io_status',lambda:dict(pending_writes=pending[0],pending_bytes=0,error=None))
    assert not core.tick()
    pending[0]=0;clock[0]+=3
    assert not core.tick() and core.paused and core.owner is None
    assert env.calls == 0


def test_physical_keypoints_preclose_branch_and_crash_recovery(tmp_path):
    class EventEnv(FakeEnv):
        def interaction_context(self):return dict(phase='grasp',target='o1')
        def step(self,action):
            observation,reward,term,trunc,info=super().step(action)
            event={3:'take',5:'stage',8:'home'}.get(self.steps)
            info['physical_events']=[dict(kind=event,obj='o1',step=self.steps)] if event else []
            return observation,reward,term,trunc,info
    env=EventEnv();core=InteractiveSession(env,tmp_path,checkpoint_interval=20)
    core.acquire('a');run(core,1,core.neutral)
    closing=core.neutral.copy();closing[6]=1
    run(core,4,closing)
    points=core.status()['branches'][0]['landmarks']
    assert [(p['step'],p['kind']) for p in points]==[(0,'grasp_ready'),(1,'pregrasp'),(3,'take'),(5,'stage')]
    assert 1 in core.branch.checkpoints and 3 in core.branch.checkpoints
    assert not points[0]['physical'] and points[-1]['physical']
    command(core,'checkpoint');snap=core.branch.checkpoints[5];core.persist()
    assert core.branch.checkpoints[5] is snap
    recovered=InteractiveSession(EventEnv(),tmp_path,session_id=core.id,recover=True)
    assert recovered.status()['branches'][0]['landmarks']==core.status()['branches'][0]['landmarks']
    core.seek(1);run(core,1,closing)
    assert core.branch_id=='b0001'
    assert all(p['step']<=2 for p in core.branch.landmarks)
    assert any(p['kind']=='stage' for p in core.branches['b0000'].landmarks)


def test_preference_scores_hidden_in_both_human_modes_and_view_is_not_action(fixture):
    core,env,_=fixture;core.acquire('a')
    assert 'scores' not in public_guidance(env.guidance(),'guided')
    assert 'scores' not in public_guidance(env.guidance(),'unguided')
    command(core,'view',view=dict(side='right',zoom=1.2))
    assert env.calls==0 and core.status()['view']['side']=='right'


def test_abandon_revokes_prior_exports_and_survives_restart(tmp_path, monkeypatch):
    from pamm.quality_tiers import tiers
    from pamm import nas_archive
    archived=[]
    monkeypatch.setattr(nas_archive,'stage',lambda *a,**k: archived.append(a) or {'status':'pending_peer'})
    core=InteractiveSession(FakeEnv(),tmp_path,nas_root=tmp_path/'nas')
    core.acquire('a');run(core,3)
    first=command(core,'export')
    assert tiers(first)['raw'] and len(archived)==1
    assert command(core,'abandon') is None
    assert core.paused and not core.closed
    assert not tiers(first)['raw']  # immutable earlier export is also revoked
    core.seek(1);run(core,2)
    second=command(core,'export')
    assert second['status']=='abandoned' and second['human_source']['abandoned']
    assert len(archived)==1 and not tiers(second)['base_bc']
    restored=InteractiveSession(FakeEnv(),tmp_path,session_id=core.id,recover=True)
    assert restored.abandoned and restored.step_number==3
    assert restored.status()['abandoned']


def test_clock_is_server_owned_and_single_lease(fixture):
    core,env,_=fixture
    assert not core.tick()
    assert core.acquire('a','alice')
    assert not core.acquire('b','bob')
    with pytest.raises(PermissionError):core.command('b',{'type':'resume','seq':0})
    command(core,'input',action=[.1]*12)
    for _ in range(20):assert not core.tick()
    assert env.calls==0
    command(core,'resume')
    assert core.tick()
    assert env.calls==1
    with pytest.raises(ValueError):core.command('a',{'type':'input','seq':core.last_seq,'action':[0.]*12})
    assert env.calls==1


def test_heartbeat_disconnect_pause_and_gripper_hold(fixture):
    core,env,clock=fixture;core.acquire('a')
    action=[.3]*12;action[6]=1.
    command(core,'input',action=action);command(core,'resume');core.tick()
    clock[0]+=3
    assert not core.tick() and core.paused
    assert core.action[6]==1 and np.count_nonzero(np.delete(core.action,6))==0
    assert core.owner is None
    with pytest.raises(PermissionError):core.command('a',{'type':'heartbeat'})
    assert core.acquire('a')
    assert not core.tick()  # reconnect/heartbeat never auto-resumes
    core.release('a');assert core.owner is None
    assert core.acquire('b');assert core.paused


def test_explicit_same_operator_handoff_invalidates_old_connection(fixture):
    core,env,_=fixture
    assert core.acquire('old-ip','Alice')
    core.command('old-ip',dict(type='input',seq=1,action=[.3]*12))
    core.command('old-ip',dict(type='resume',seq=2))
    before=core.status()
    assert not core.acquire('new-ip','Alice')  # no implicit takeover
    assert not core.acquire('new-ip','Bob',takeover=True)
    assert core.acquire('new-ip','Alice',takeover=True)
    assert core.paused and core.pending_steps==0
    assert np.count_nonzero(np.delete(core.action,6))==0
    core.release('old-ip')  # late old socket close cannot release the new lease
    assert core.owner=='new-ip'
    for kind in ('heartbeat','step','abandon'):
        with pytest.raises(PermissionError):core.command('old-ip',dict(type=kind,seq=100,count=1))
    assert not core.tick() and env.calls==0
    core.command('new-ip',dict(type='abandon',seq=1))
    assert core.abandoned and core.status()['status_revision']>before['status_revision']


def test_expired_lease_can_be_claimed_without_socket_close(fixture):
    core,_,clock=fixture
    assert core.acquire('half-open','Alice')
    clock[0]+=3
    assert core.acquire('new','Bob')
    assert core.paused and core.owner=='new'
    assert any(e['event']=='lease_expired' for e in core.audit)


def test_native_mapping_and_action_validation(fixture):
    core,_,_=fixture;core.acquire('a')
    action=core.keys_action(['w','q'],'base')
    assert action[7]>0 and action[9]>0 and action[11]>0 and action[0]==0
    action=core.keys_action(['w','z'],'arm')
    assert action[0]>0 and action[3]>0 and action[11]<=0 and action[7]==0
    for invalid in ([0]*11,[float('nan')]*12,[2.]*12):
        with pytest.raises(ValueError):command(core,'input',action=invalid)
    with pytest.raises(ValueError):command(core,'step',count=201)


def test_keyboard_records_native_actions_and_rewind_never_readapts(tmp_path):
    class KeyboardEnv(FakeEnv):
        def keyboard_action(self, request):
            native=request.copy();native[0]+=.2;native[-1]=1.
            return native
    core=InteractiveSession(KeyboardEnv(),tmp_path)
    core.acquire('a')
    command(core,'step',count=4,action=[0.]*12,control_profile='keyboard_hold_v1')
    for _ in range(4):assert core.tick()
    assert all(a[0]==np.float32(.2) and a[-1]==1 for a in core.branch.actions)
    original=core.env.x
    core.seek(3);assert np.isclose(core.env.x,.6)
    core.seek(4);assert core.env.x==original
    command(core,'step',count=1,action=[0.]*12)  # raw TAS remains raw
    core.tick();assert core.branch.actions[-1][0]==0.


def test_pauses_excluded_real_zero_actions_preserved(fixture):
    core,env,_=fixture;core.acquire('a')
    run(core,5)
    for _ in range(40):core.tick()
    run(core,2)
    assert len(env.actions)==7
    exported=command(core,'export',success=True)
    assert exported['task_success'] is False
    assert np.load(Path(exported['directory'])/'actions.npy').shape==(7,12)
    assert exported['human_source']['simulation_hz']==20


def test_seek_forks_without_splicing_or_destroying_future(fixture):
    core,env,_=fixture;core.acquire('a')
    a=np.zeros(12);a[0]=.2
    run(core,30,a.tolist())
    original=core.branch_id
    before=env.calls
    command(core,'seek',step=23)
    assert env.calls-before==3
    assert core.step_number==23 and abs(env.x-4.6)<1e-6
    a[0]=-.1;run(core,2,a.tolist())
    child=core.branch_id
    assert child!=original and len(core.branches[original].actions)==30
    assert core.branches[original].sealed
    current=command(core,'export')
    old=command(core,'export',branch_id=original)
    np.testing.assert_allclose(np.load(Path(current['directory'])/'actions.npy')[:,0], [.2]*23+[-.1]*2)
    np.testing.assert_allclose(np.load(Path(old['directory'])/'actions.npy')[:,0], [.2]*30)
    assert core.branch_id==child and core.step_number==25
    assert abs(env.x-4.4)<1e-6
    command(core,'seek',step=30,branch_id=original)
    assert abs(env.x-6.)<1e-6


def test_unguided_never_transmits_hidden_guidance(tmp_path):
    core=InteractiveSession(FakeEnv(),tmp_path,mode='unguided');core.acquire('a')
    status=core.status()
    assert status['mode']=='unguided'
    text=json.dumps(status['guidance'])
    for secret in ('scores','quality','requested_action','planned_path','actual_path'):
        assert secret not in text
    assert status['guidance']['map']['robot']
    assert status['guidance']['objects'][0]['home']=='drawer'
    with pytest.raises(PermissionError):command(core,'replan')


def test_crash_recovery_replays_only_committed_tail(tmp_path):
    core=InteractiveSession(FakeEnv(),tmp_path,session_id='abc');core.acquire('a')
    a=[0.]*12;a[0]=.15
    run(core,27,a)
    restored=FakeEnv()
    resumed=InteractiveSession(restored,tmp_path,session_id='abc',recover=True)
    assert resumed.step_number==27
    assert len(restored.actions)==27 and abs(restored.x-4.05)<1e-6
    assert restored.calls==7
    assert resumed.paused and resumed.owner is None
    assert not resumed.tick()
    assert len(list((tmp_path/'abc'/'objects').glob('*.pkl')))>=2


def test_export_preserves_finished_live_state(fixture):
    core,env,_=fixture;core.acquire('a')
    run(core,3)
    original=core.branch_id
    command(core,'seek',step=1)
    run(core,1)
    core.finished=True
    command(core,'export',branch_id=original)
    assert core.finished


def test_checkpoint_store_long_shared_history_has_linear_objects(tmp_path, monkeypatch):
    import sys, types
    module=types.ModuleType("pamm.interactive_env")
    exec("from dataclasses import dataclass\n@dataclass(frozen=True)\nclass HistoryNode:\n    previous: object\n    transition: dict", module.__dict__)
    monkeypatch.setitem(sys.modules,"pamm.interactive_env",module)
    HistoryNode=module.HistoryNode
    from pamm.interactive_journal import Journal, Snapshot
    journal=Journal(tmp_path/'journal')
    head=None
    for index in range(2400):
        head=HistoryNode(head,dict(index=index,image=np.full((4,4,3),index%255,np.uint8)))
    journal.save(dict(current=Snapshot(dict(history_head=head))))
    before=len(list(journal.objects.glob('*.pkl')))
    assert before==2401
    for index in range(2400,2410):head=HistoryNode(head,dict(index=index))
    journal.save(dict(current=Snapshot(dict(history_head=head))))
    assert len(list(journal.objects.glob('*.pkl')))-before==11
    restored=Journal(tmp_path/'journal').load()['current'].state['history_head']
    count=0
    while restored is not None:
        assert restored.transition['index']==2409-count
        count+=1;restored=restored.previous
    assert count==2410


def test_controller_can_close_and_release_simulation_slot(fixture):
    core,env,_=fixture;core.acquire('a');run(core,3)
    result=command(core,'close')
    assert result['closed'] and len(result['exports'])==1
    assert core.closed and env.closed
    assert not core.tick()


def test_two_sessions_have_independent_physics_and_histories(tmp_path):
    alice=InteractiveSession(FakeEnv(),tmp_path,nickname='Alice')
    bob=InteractiveSession(FakeEnv(),tmp_path,nickname='Bob')
    alice.acquire('a');bob.acquire('a')
    action=[0.]*12;action[0]=.4
    run(alice,3,action)
    assert bob.step_number==0 and bob.env.x==0
    run(bob,2)
    command(alice,'seek',step=1)
    assert bob.step_number==2 and len(bob.branch.actions)==2
    assert alice.directory!=bob.directory


class BeforeActionStopEnv(FakeEnv):
    def __init__(self):
        super().__init__();self.reject=False
    def checkpoint(self):
        return dict(super().checkpoint(),truncated=self._truncated)
    def restore(self,value):
        super().restore(value);self._truncated=value.get('truncated',False)
    def step(self,action):
        if self.reject:
            self._truncated=True
            return {},0.,False,True,{'step':self.steps,'end_reason':'furniture_guard_before_action'}
        return super().step(action)


def test_pre_action_stop_has_no_fake_transition_and_recovers_terminal(tmp_path):
    env=BeforeActionStopEnv();core=InteractiveSession(env,tmp_path,session_id='no_step');core.acquire('a')
    run(core,3)
    env.reject=True
    command(core,'step',count=1,action=[.1]*12)
    assert not core.tick()
    assert core.step_number==3 and len(core.branch.actions)==3 and len(env.actions)==3
    assert core.finished and core.paused and core.pending_steps==0
    rejected=[e for e in core.audit if e['event']=='attempted_not_executed']
    assert len(rejected)==1 and rejected[0]['step']==3
    restored=BeforeActionStopEnv()
    resumed=InteractiveSession(restored,tmp_path,session_id='no_step',recover=True)
    assert resumed.step_number==3 and resumed.finished and restored._truncated
    assert len(restored.actions)==3


def test_seek_reconstruction_rejects_unexecuted_saved_action_transactionally(tmp_path):
    env=BeforeActionStopEnv();core=InteractiveSession(env,tmp_path);core.acquire('a')
    run(core,5,[.2]*12)
    before=env.x
    env.reject=True
    with pytest.raises(RuntimeError,match='not executed during reconstruction'):
        command(core,'seek',step=3)
    assert core.step_number==5 and len(env.actions)==5 and env.x==before
    assert not core.finished and not env._truncated


def test_crash_tail_reconstruction_rejects_unexecuted_saved_action(tmp_path):
    env=BeforeActionStopEnv();core=InteractiveSession(env,tmp_path,session_id='tail');core.acquire('a')
    run(core,23,[.1]*12)
    original=(tmp_path/'tail'/'events.jsonl').read_bytes()
    rejecting=BeforeActionStopEnv();rejecting.reject=True
    with pytest.raises(RuntimeError,match='not executed during reconstruction'):
        InteractiveSession(rejecting,tmp_path,session_id='tail',recover=True)
    assert (tmp_path/'tail'/'events.jsonl').read_bytes()==original


def test_checkpoint_model_shared_after_wrapper_recreation_and_restart(tmp_path,monkeypatch):
    import sys,types
    from pamm.interactive_journal import Journal,Snapshot
    module=types.ModuleType('pamm.interactive_env')
    exec('from dataclasses import dataclass\n@dataclass(frozen=True)\nclass ReplayModel:\n    manifest: dict',module.__dict__)
    monkeypatch.setitem(sys.modules,'pamm.interactive_env',module)
    manifest=dict(binary_sha256='mjb-hash',xml_sha256='xml-hash',schema='schema',state='integration',
                  mujoco_version='3.3.1',model_source='compiled_runtime',binary_zlib_base64='payload')
    journal=Journal(tmp_path)
    journal.save(dict(current=Snapshot(dict(model_ref=module.ReplayModel(manifest)))))
    assert len(list(journal.objects.glob('*.pkl')))==2
    journal.save(dict(current=Snapshot(dict(model_ref=module.ReplayModel(dict(manifest))))))
    assert len(list(journal.objects.glob('*.pkl')))==3
    restarted=Journal(tmp_path);restarted.load()
    restarted.save(dict(current=Snapshot(dict(model_ref=module.ReplayModel(dict(manifest))))))
    assert len(list(journal.objects.glob('*.pkl')))==4


def test_contact_policy_tracks_live_rewind_branch_and_restart(fixture):
    core, env, _ = fixture
    policies = []
    env.set_contact_response = policies.append
    core.acquire('a')
    run(core, 2)
    env.human_contact_response = 'annotate_v2'
    run(core, 2)
    assert policies == ['strict', 'strict', 'annotate_v2', 'annotate_v2']
    core.pause(); core.seek(3)
    assert policies[-3:] == ['strict', 'strict', 'annotate_v2']
    run(core, 1)
    assert core.branch.contact_responses == {0:'strict', 1:'strict', 2:'annotate_v2', 3:'annotate_v2'}
    core.persist()
    recovered = FakeEnv(); recovered.set_contact_response = policies.append
    recovered.human_contact_response = 'annotate_v2'
    clone = InteractiveSession(recovered, core.directory.parent, session_id=core.id, recover=True)
    clone.recover()
    clone.seek(4)
    assert clone.branch.contact_responses[3] == 'annotate_v2'


def test_close_exports_only_current_branch_and_indexes_the_rest(fixture):
    core,env,_=fixture;core.acquire('a')
    a=np.zeros(12);a[0]=.2
    run(core,30,a.tolist())
    original=core.branch_id
    command(core,'seek',step=10)
    run(core,5)
    current=core.branch_id
    result=command(core,'close')
    assert result['closed'] and len(result['exports'])==1
    assert result['exports'][0]['human_source']['branch_id']==current
    index=json.loads((core.directory/'branches.json').read_text())
    rows={r['id']:r for r in index['branches']}
    assert rows[current]['current'] and rows[current]['exports']
    assert rows[original]['steps']==30 and not rows[original]['exports']
    actions=np.load(core.directory/'branch_actions.npz')
    assert actions[original].shape==(30,12) and actions[current].shape==(15,12)


def test_close_does_not_repeat_an_explicit_export(fixture):
    core,env,_=fixture;core.acquire('a');run(core,4)
    command(core,'export')
    result=command(core,'close')
    assert result['exports']==[]
    assert sum(e['event']=='export' for e in core.audit)==1


def test_persist_size_stays_flat_and_recovers_branches(tmp_path):
    core=InteractiveSession(FakeEnv(),tmp_path,clock=lambda:100.);core.acquire('a')
    a=np.zeros(12);a[0]=.1
    run(core,200,a.tolist())
    command(core,'seek',step=100);run(core,40)
    command(core,'seek',step=50);run(core,40)
    core.persist();core.journal.flush()
    first=(core.directory/'checkpoint.pkl').stat().st_size
    run(core,200,a.tolist());run(core,200,a.tolist());core.persist();core.journal.flush()
    second=(core.directory/'checkpoint.pkl').stat().st_size
    assert second < first + 400*60            # sealed branches are written once, actions packed
    saved={b.id:(len(b.actions),dict(b.contact_responses),sorted(b.checkpoints)) for b in core.branches.values()}
    audit=len(core.audit)
    core.journal.close()
    again=InteractiveSession(FakeEnv(),tmp_path,session_id=core.id,recover=True,clock=lambda:100.)
    assert {b.id:(len(b.actions),dict(b.contact_responses),sorted(b.checkpoints)) for b in again.branches.values()}==saved
    assert len(again.audit)>=audit and again.audit[0]['event']=='created'
    np.testing.assert_allclose(again.branches['b0000'].actions[5],a)


def test_recovery_sets_an_uncheckpointed_rewind_aside_and_resumes_before_it(tmp_path):
    core=InteractiveSession(FakeEnv(),tmp_path,session_id="ed",async_journal=False);core.acquire("a")
    a=[0.]*12;a[0]=.15
    run(core,27,a)
    core.journal.flush() if hasattr(core.journal,"flush") else None
    events=tmp_path/"ed"/"events.jsonl"
    with events.open("a") as stream:
        stream.write(json.dumps(dict(event="seek",branch_id="b0000",step=20,restored_step=20))+"\n")
        stream.write(json.dumps(dict(event="action",branch_id="b0001",step=21,action=a))+"\n")
    resumed=InteractiveSession(FakeEnv(),tmp_path,session_id="ed",recover=True)
    assert resumed.step_number==27
    aside=list((tmp_path/"ed").glob("events.uncommitted-*.jsonl"))
    assert len(aside)==1 and len(aside[0].read_text().splitlines())==2
    assert "\"seek\"" not in events.read_text()
    again=InteractiveSession(FakeEnv(),tmp_path,session_id="ed",recover=True)
    assert again.step_number==27
