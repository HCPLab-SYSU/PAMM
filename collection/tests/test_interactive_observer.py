from types import SimpleNamespace
import numpy as np
from pamm.interactive_observer import PhysicalEvents, ObservedTravel


def state(z=1., **extra):
    return dict(pos=[0.,0.,z], supported=True, support='fixture:counter',
        stable=True,released=True,home=False,contacts=0,bilateral_contact=False,**extra)


def lifted():
    s=state(1.1)
    s.update(supported=False,stable=False,released=False,contacts=2,bilateral_contact=True)
    return s


def test_grasp_requires_physical_lift_and_contacts_not_command():
    obs=PhysicalEvents({'a':state()})
    for _ in range(10): obs.observe({'a':state()},True)
    assert obs.takes==0 and obs.held is None
    s=state();s.update(contacts=2,bilateral_contact=True,released=False)
    for _ in range(10): obs.observe({'a':s},True)
    assert obs.takes==0  # pinched against support is not a successful take
    obs.observe({'a':lifted()},True)
    assert obs.takes==1 and obs.held=='a'
    obs.observe({'a':lifted()},True)
    assert obs.takes==1


def test_release_is_not_placement_until_supported_and_settled():
    obs=PhysicalEvents({'a':state()})
    obs.observe({'a':lifted()},True);obs.observe({'a':lifted()},True)
    falling=state(1.1);falling.update(stable=False,supported=False,support=None)
    events=obs.observe({'a':falling},True)
    assert [e['kind'] for e in events]==['drop']
    assert not obs.staged
    placed=state();placed['pos'][0]=.3
    events=obs.observe({'a':placed},False)
    assert events[0]['kind']=='stage'
    assert obs.staged=={'a'}
    assert obs.observe({'a':placed},False)==[]
    assert obs.takes==1


def travel_fixture():
    xy=np.zeros(2)
    events=SimpleNamespace(events=[])
    travel=ObservedTravel(None,['a','b'],events,position_reader=lambda:xy.copy())
    def step(distance,event=None):
        travel.before();xy[0]+=distance
        if event: events.events.append(event)
        return travel.after()
    return travel,step,events


def test_actual_next_grasp_owns_approach_even_when_guidance_would_select_other():
    nav,step,events=travel_fixture()
    step(1.)
    step(2.,dict(kind='take',obj='b'))
    step(3.,dict(kind='stage',obj='b'))
    assert nav.items['b']['actual_length']==6.
    step(2.,dict(kind='take',obj='a'))
    step(1.,dict(kind='home',obj='a'))
    step(2.,dict(kind='take',obj='b'))
    step(1.,dict(kind='home',obj='b'))
    summary=nav.summary({'a':True,'b':True})
    assert summary['items']['b']['actual_length']==9.
    assert summary['items']['a']['actual_length']==3.
    assert summary['total_length']==12.
    assert len(summary['items']['b']['segments'])==2


def test_trailing_motion_is_unassigned():
    nav,step,_=travel_fixture()
    step(2.,dict(kind='take',obj='a'));step(1.,dict(kind='home',obj='a'))
    step(2.,dict(kind='take',obj='b'));step(1.,dict(kind='home',obj='b'))
    assert nav.summary({'a':True,'b':True})['startup_or_unassigned_length']==0.
    step(1.)
    assert nav.summary({'a':True,'b':True})['startup_or_unassigned_length']==1.


def test_switch_after_drop_before_stable_support_keeps_attribution_unknown():
    nav,step,events=travel_fixture()
    step(2.,dict(kind='take',obj='a'))
    step(.5,dict(kind='drop',obj='a'))
    step(.3,dict(kind='take',obj='b'))
    step(.4,dict(kind='stage',obj='a'))  # A settling later cannot close B's carry.
    step(1.,dict(kind='home',obj='b'))
    summary=nav.summary({'a':True,'b':True})
    assert summary['items']['a']['actual_length']==2.5
    assert np.isclose(summary['items']['b']['actual_length'],1.4)
    assert np.isclose(summary['startup_or_unassigned_length'],.3)
    assert np.isclose(summary['total_length'],4.2)
    assert all(r['attribution_ambiguous'] for r in summary['items'].values())
    assert summary['uncertainties'][0]['reason']=='new_grasp_before_previous_stable_release'
    assert summary['items']['a']['segments'][-1]['placement']=='unsettled_interrupt'


def test_airborne_regrasp_accumulates_distance():
    nav,step,events=travel_fixture()
    step(2.,dict(kind='take',obj='a'))
    step(.5,dict(kind='drop',obj='a'))
    step(.3,dict(kind='take',obj='a'))
    step(.2,dict(kind='home',obj='a'))
    summary=nav.summary({'a':True,'b':False})
    assert summary['items']['a']['actual_length']==3.
    assert summary['items']['a']['segments'][0]['regrasp_frames']==[3]
    assert summary['uncertainties']==[]


def test_bilateral_contacts_use_robot_declared_finger_geometries(monkeypatch):
    from pamm.interactive_observer import physical_states
    import pamm.home_status as home
    names=['a_g0','gripper0_right_finger1_collision',
        'gripper0_right_finger1_pad_collision','gripper0_right_finger2_collision',
        'gripper0_right_hand_collision']
    model=SimpleNamespace(ngeom=len(names),geom_name2id=names.index,
        geom_id2name=lambda i:names[i],body_name2id=lambda n:0,
        body_jntadr=np.array([0]),jnt_dofadr=np.array([0]))
    data=SimpleNamespace(qvel=np.zeros(6),ncon=2,
        contact=[SimpleNamespace(geom1=0,geom2=1),SimpleNamespace(geom1=0,geom2=2)])
    gripper=SimpleNamespace(important_geoms=dict(
        left_finger=[names[1],names[2]],right_finger=[names[3]]))
    env=SimpleNamespace(sim=SimpleNamespace(model=model,data=data),
        robots=[SimpleNamespace(gripper={'right':gripper})])
    ctrl=SimpleNamespace(env=env,obj_pos=lambda name:np.array([0.,0.,1.1]))
    monkeypatch.setattr(home,'evaluate_home',lambda *a:SimpleNamespace(state='false',reason='outside'))
    specs={'a':dict(home='tray')}
    assert not physical_states(ctrl,specs,{})['a']['bilateral_contact']
    data.contact[1]=SimpleNamespace(geom1=0,geom2=3)
    observed=physical_states(ctrl,specs,{})['a']
    assert observed['bilateral_contact'] and observed['contacts']==2
    assert observed['finger_contacts']==[[0,'right','left'],[0,'right','right']]
    data.contact[1]=SimpleNamespace(geom1=0,geom2=4)
    assert not physical_states(ctrl,specs,{})['a']['bilateral_contact']
