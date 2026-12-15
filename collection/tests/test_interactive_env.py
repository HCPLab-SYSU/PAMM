"""Contract tests isolate policy input/recording semantics from scene loading.

The separate real simulator diagnostic verifies native integration and images;
these tests exercise sparse terminal behavior, rewind state and no-assist guard.
"""
from copy import deepcopy
from types import SimpleNamespace
import pickle
import numpy as np
import pytest
pytest.importorskip('gymnasium')
from pamm.interactive_env import PreferenceTidyEnv, HistoryNode
from pamm.interactive_observer import PhysicalEvents, ObservedTravel


def obs(value=0.):
    return dict(image=np.zeros((224,224,3),np.uint8),wrist_image=np.zeros((224,224,3),np.uint8),
        state=np.full(20,value,np.float32),priv=np.array([value],np.float32),collide=False,collide_mm=0)


def harness(monkeypatch):
    import pamm.interactive_env as module
    import pamm.grasp_constraint as attachment
    import pamm.replay_state as replay
    env=PreferenceTidyEnv()
    env._closed=False;env.ctx={};env.target='G';env.max_steps=3;env.guidance_enabled=False
    data=SimpleNamespace(qpos=np.array([0.]),qvel=np.array([0.]))
    sim=SimpleNamespace(data=data,model=SimpleNamespace(njnt=0))
    env.env=SimpleNamespace(sim=sim,robots=[],_observables={},rng=np.random.default_rng(7),timestep=0)
    def physics_step(a):
        env.last_action=a.copy();data.qpos+=a[0];env.env.timestep+=1
    env.env.step=physics_step
    env.ctrl=SimpleNamespace(grasp_assist=False,_sticky_body=None,_sticky_grasp=None,
        _semantic_specs={'a':{'home':'tray'}},g0=6,g1=7,env=env.env,
        obj_pos=lambda name:np.array([float(data.qpos[0]),0.,0.]))
    env.specs={'a':{'home':'tray'}};env.fixtures={}
    env.states={'a':dict(pos=[0.,0.,1.],stable=True,released=True,home=False,supported=True,
        support='fixture:counter',contacts=0,bilateral_contact=False)}
    monkeypatch.setattr(module,'physical_states',lambda *a:deepcopy(env.states))
    monkeypatch.setattr(attachment,'slots',lambda sim:[])
    initial=obs();env.rec=SimpleNamespace(_pending_obs=initial,final_obs=None,transitions=[],
        _pending_replay={'state':np.array([0.])},_step_replay=None,_step_obs=None,_terminal_awarded=False)
    env.observer=PhysicalEvents(env.states)
    env.rec.object_travel=ObservedTravel(env.ctrl,['a'],env.observer,
        position_reader=lambda:data.qpos.copy())
    component=dict(F=0.,C=0.,S=0.,subcomponents={})
    def on_step(a):
        next_obs=obs(float(data.qpos[0]))
        env.rec.transitions.append(dict(obs=env.rec._pending_obs,next_obs=next_obs,action=a.copy(),
            reward_components=deepcopy(component)))
        env.rec.final_obs=env.rec._pending_obs=next_obs
    env.rec._on_step=on_step
    env.contact_monitor=SimpleNamespace(before=lambda:None,after=lambda:dict(max_penetration_m=0.,substeps=1,contacts={}))
    env.steps=0;env._terminated=env._truncated=env._awarded=False;env.end_reason=None
    env.quality_events=[];env.boundary_events=[];env.quality={};env.scores=component;env._previous_arm=np.zeros(7)
    env._previous_arm_delta=None;env._request=None;env._request_start=0;env._request_origin=None
    env._guidance_error=None;env.segments=[];env.path=[[0.,0.]]
    env.initial_state_id='mock-initial';env.room_identity='mock-room'
    env._decision_head=None
    env.planner=SimpleNamespace(decisions=[])
    env.reader=SimpleNamespace(component_history=SimpleNamespace(decisions=[],n_take=0))
    monkeypatch.setattr(replay,'snapshot',lambda ctrl:dict(state=data.qpos.copy(),controller='{}',state_spec=1))
    monkeypatch.setattr(replay,'restore_physics',lambda native,state:data.qpos.__setitem__(slice(None),state['state']))
    monkeypatch.setattr(replay,'restore_controller',lambda *a:None)
    return env


def test_sparse_reward_native_action_and_private_state(monkeypatch):
    env=harness(monkeypatch)
    action=np.zeros(12,np.float32);action[0]=.5;action[11]=1.
    observed,reward,terminated,truncated,info=env.step(action)
    assert np.array_equal(env.last_action,action)
    assert reward==0 and not terminated and not truncated
    assert 'privileged' in info and 'priv' not in observed and 'privileged' not in observed
    assert env.observation_space.contains(observed)
    env.states['a']['home']=True
    observed,reward,terminated,truncated,info=env.step(action)
    assert reward==10 and terminated and not truncated
    with pytest.raises(RuntimeError,match='Episode ended'):env.step(action)


def test_budget_and_no_assistance_guard(monkeypatch):
    env=harness(monkeypatch)
    env.ctrl._sticky_body='a_main'
    with pytest.raises(RuntimeError,match='forbids grasp assistance'):env.step(np.zeros(12,np.float32))
    assert env.steps==0
    env.ctrl._sticky_body=None
    for _ in range(3): result=env.step(np.zeros(12,np.float32))
    assert result[1:4]==(0.,False,True)
    assert result[4]['end_reason']=='step_limit'


def test_checkpoint_rewinds_full_selected_prefix_and_can_branch(monkeypatch):
    env=harness(monkeypatch)
    env.max_steps=10
    action=np.zeros(12,np.float32);action[0]=.25
    env.step(action)
    checkpoint=env.checkpoint()
    # The checkpoint references an immutable prefix, not an ever-growing list.
    assert isinstance(checkpoint['history_head'],HistoryNode)
    assert not {'path','segments','quality_events'} & checkpoint['local'].keys()
    assert 'events' not in checkpoint['observer']
    expected=env.step(action)
    old_head=env._history_head
    env.restore(checkpoint)
    actual=env.step(action)
    assert np.array_equal(actual[0]['state'],expected[0]['state'])
    assert actual[1:4]==expected[1:4]
    assert env.steps==2 and len(env.rec.transitions)==2
    assert old_head.previous is checkpoint['history_head']
    env.restore(checkpoint)
    env.step(-action)
    assert env.rec.final_obs['state'][0]==0.
    assert old_head.transition['next_obs']['state'][0]==.5


def test_guidance_query_disabled_does_not_create_planner_requests(monkeypatch):
    env=harness(monkeypatch)
    env.planner.next_action=lambda:pytest.fail('Policy step invoked a planner')
    env.step(np.zeros(12,np.float32))
    assert env.planner.decisions==[]


def test_guidance_query_is_observational_without_mode_leak(monkeypatch):
    env=harness(monkeypatch)
    env.env.fixtures={}
    env.env.get_ep_meta=lambda:dict(lang='Tidy the kitchen')
    env.env.sim.data.get_body_xmat=lambda body:np.eye(3).reshape(-1)
    env.planner.next_action=lambda:pytest.fail('Guidance read spent a request')
    before=deepcopy(vars(env.observer))
    guide=env.guidance()
    assert guide['enabled'] is False and guide['requested_action'] is None
    assert guide['map']['planned_path']==[]
    assert guide['scores']==env.scores
    assert env.observer.events==before['events']
    assert env.steps==0 and env.planner.decisions==[]


def test_pre_action_furniture_stop_does_not_invent_a_transition(monkeypatch):
    from pamm.furniture_guard import FurnitureDisturbance
    env=harness(monkeypatch)
    def rejected(action):
        env.rec._step_obs={'would_be':'input_boundary'}
        env.rec.object_travel.pending=np.array([9.,9.])
        raise FurnitureDisturbance('released_support_not_settled')
    env.env.step=rejected
    result=env.step(np.zeros(12,np.float32))
    assert result[1:4]==(0.,False,True)
    assert result[4]['end_reason']=='furniture_guard_before_action'
    assert env.steps==0 and env.rec.transitions==[]
    assert env.rec._step_obs is None and env.rec.object_travel.pending is None
    assert env.boundary_events[-1]['executed'] is False


def test_controller_checkpoint_preserves_native_reference_aliases():
    from pamm.interactive_env import _owned_fields,_restore_fields
    position=np.array([1.,2.,3.])
    orientation=np.eye(3)
    native=SimpleNamespace(ref_pos=position,initial_ref_pos=position,
        ref_ori_mat=orientation,initial_ref_ori_mat=orientation)
    checkpoint=_owned_fields(native)
    fresh=SimpleNamespace(ref_pos=np.zeros(3),initial_ref_pos=np.ones(3))
    _restore_fields(fresh,pickle.loads(pickle.dumps(checkpoint)))
    fresh.ref_pos[:]+=1.
    fresh.ref_ori_mat[0,0]=.5
    assert fresh.initial_ref_pos is fresh.ref_pos
    assert fresh.initial_ref_ori_mat is fresh.ref_ori_mat
    assert np.array_equal(fresh.initial_ref_pos,[2.,3.,4.])
    assert fresh.initial_ref_ori_mat[0,0]==.5
    assert np.array_equal(checkpoint['ref_pos'],[1.,2.,3.])


def test_grasp_contacts_recorded_but_deep_finger_and_palm_penetration_not_exempt():
    from pamm.interactive_env import ContactMonitor
    names=['a_g0','gripper0_right_finger1_collision','gripper0_right_finger2_collision',
        'gripper0_right_hand_collision']
    data=SimpleNamespace(ncon=1,contact=[SimpleNamespace(geom1=0,geom2=1,dist=-.0005)])
    model=SimpleNamespace(ngeom=len(names),geom_name2id=names.index,geom_id2name=lambda i:names[i])
    sim=SimpleNamespace(data=data,model=model,step=lambda:None,step2=lambda:None)
    gripper=SimpleNamespace(important_geoms=dict(left_finger=[names[1]],right_finger=[names[2]]))
    env=SimpleNamespace(sim=sim,robots=[SimpleNamespace(gripper={'right':gripper})])
    ctrl=SimpleNamespace(env=env,_semantic_specs={'a':{}},_observed_held_body='a_main')
    monitor=ContactMonitor(ctrl)
    monitor.before();monitor.observe()
    assert monitor.frame['max_penetration_m']==0.
    assert list(monitor.frame['grasp_contacts'].values())==[.0005]
    data.contact[0].dist=-.006
    monitor.before();monitor.observe()
    assert monitor.frame['max_penetration_m']==.006
    assert monitor.frame['contacts'] and monitor.frame['grasp_contacts']
    data.contact[0].geom2=3
    monitor.before();monitor.observe()
    assert monitor.frame['max_penetration_m']==.006
    assert monitor.frame['contacts'] and not monitor.frame['grasp_contacts']


def test_vector_contact_filter_matches_full_scan_evidence():
    from pamm.interactive_env import ContactMonitor
    names=['a_g0','gripper0_right_finger1_collision','gripper0_right_finger2_collision',
        'gripper0_right_hand_collision','robot0_arm','wall','floor','mobilebase0_base','b_g0']
    contacts=np.rec.array([(0,1,-.0005),(0,2,-.006),(0,3,-.006),(4,5,-.002),
        (7,6,-.005),(1,2,-.002),(8,5,-.02),(0,5,-.007),(4,3,-.001),(4,5,.003)],
        dtype=[('geom1','i4'),('geom2','i4'),('dist','f8')])
    data=SimpleNamespace(ncon=len(contacts),contact=contacts)
    model=SimpleNamespace(ngeom=len(names),geom_name2id=names.index,geom_id2name=lambda i:names[i])
    sim=SimpleNamespace(data=data,model=model,step=lambda:None,step2=lambda:None)
    gripper=SimpleNamespace(important_geoms=dict(left_finger=[names[1]],right_finger=[names[2]]))
    env=SimpleNamespace(sim=sim,robots=[SimpleNamespace(gripper={'right':gripper})])
    ctrl=SimpleNamespace(env=env,_semantic_specs={'a':{},'b':{}},_observed_held_body='a_main')
    monitor=ContactMonitor(ctrl)
    monitor.before();monitor.observe();full=deepcopy(monitor.frame)
    monitor.before();data._data=SimpleNamespace(contact=contacts)
    monitor.observe()
    assert monitor.frame==full


def test_advisory_keeps_evidence_and_allows_recovery_strict_still_stops(monkeypatch):
    for policy in ('strict', 'annotate_v2'):
        env = harness(monkeypatch)
        env.max_steps = 20
        env.set_contact_response(policy)
        env.ctrl._furniture_watch = {'latch': {'reason': 'non_task_furniture_disturbance', 'displacement': .0021}}
        env.contact_monitor.after = lambda: dict(max_penetration_m=.006, substeps=25, contacts={})
        result = env.step(np.zeros(12, np.float32))
        assert result[3] == (policy == 'strict')
        if policy == 'strict':
            assert not result[4]['quality']['automatic_pass']
            assert {e['kind'] for e in env.quality_events} == {'severe_penetration', 'furniture_disturbance'}
        else:
            assert 'penetration' in result[4]['quality']['flags']
            assert result[4]['quality']['automatic_pass']
            env.ctrl._furniture_watch['latch'] = None
            env.contact_monitor.after = lambda: dict(max_penetration_m=0., substeps=25, contacts={})
            assert not env.step(np.zeros(12, np.float32))[3]
            assert result[4]['quality']['flags'] == ['penetration']
            env.contact_monitor.after = lambda: dict(max_penetration_m=0., substeps=25, contacts={}, numerical_warnings=['badqpos'])
            result = env.step(np.zeros(12, np.float32))
            assert result[3] and result[4]['end_reason'] == 'invalid_physics'


def test_feedback_support_and_strict_stop_recovery(monkeypatch):
    env = harness(monkeypatch)
    env.observer.held = 'a'
    env.states['a'].update(supported=True, released=False, stable=False)
    env.specs['a']['asset_variant'] = 'Reamer004'
    message = env.operator_feedback()
    assert '仍在夹爪中' in message['support'] and '支撑接触' in message['support']
    assert message['recovery_step'] is None
    env.steps = 100; env._truncated = True; env.end_reason = 'furniture_disturbance'
    message = env.operator_feedback()
    assert message['recovery_step'] == 99
    assert message['alerts'][0]['level'] == 'stop'
    env.end_reason = 'invalid_physics'
    assert env.operator_feedback()['recovery_step'] is None


def test_stable_release_same_frame_keeps_transport_anchor():
    initial={'a':dict(pos=[0.,0.,1.],stable=True,released=True,supported=True,support='fixture:counter',contacts=0)}
    observer=PhysicalEvents(initial)
    for _ in range(2):
        observer.observe({'a':dict(initial['a'],pos=[0.,0.,1.1],stable=False,released=False,supported=False,contacts=2,bilateral_contact=True)},True)
    assert observer.held=='a'
    emitted=observer.observe({'a':dict(initial['a'],pos=[2.,0.,1.])},False)
    assert next(e for e in emitted if e['kind']=='stage')['moved_m']==2.
    assert 'a' in observer.staged


def test_stage_retry_closes_from_original_request_without_rewriting_putdown(monkeypatch):
    env=harness(monkeypatch);env._request=('stage','a')
    env._request_origin=deepcopy(env.states);env.states['a']['pos']=[2.,0.,1.]
    calls=[];env._advance_guidance=lambda:calls.append('next')
    emitted=[dict(kind='putdown',obj='a',home=False,step=1)]
    env._close_observed_requests(emitted)
    assert calls==['next'] and 'a' in env.observer.staged
    assert emitted[0]['kind']=='putdown' and 'stage_request_completed' in emitted[0]
