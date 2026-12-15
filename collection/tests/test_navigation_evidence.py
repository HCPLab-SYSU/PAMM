from pamm.navigation_evidence import path_score
from pamm.furniture_guard import disturbance
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np


def test_same_choice_but_actual_detour_lowers_path_efficiency():
    assert path_score(2., 2., True) == (1., None)
    assert path_score(2., 4., True) == (.5, None)


def test_failed_missing_or_inaccurate_reference_is_not_perfect_efficiency():
    for reference, actual, arrived in [(2., 3., False), (None, 3., True),
                                       (0., 0., True), (3., 2., True)]:
        assert path_score(reference, actual, arrived)[0] is None


def test_shallow_contact_plus_drawer_motion_stops_without_deep_penetration():
    assert disturbance(2, -.0021, .00001, True)
    assert disturbance(3, .011, .00001, True)
    assert not disturbance(2, .000008, 0., False)
    assert not disturbance(2, .003, 0., False)


def test_fixture_topology_covers_door_children_and_invalidates_on_model_restore():
    from pamm.furniture_guard import joint_geometry
    def model(name):
        return SimpleNamespace(njnt=1,ngeom=3,joint_id2name=lambda _:name,
            jnt_type=[2],jnt_qposadr=[0],jnt_bodyid=[1],
            geom_bodyid=[0,1,2],body_parentid=[0,0,1])
    env=SimpleNamespace(fixtures={'drawer':None},sim=SimpleNamespace(model=model('drawer_slide')))
    joints,geoms=joint_geometry(env)
    assert geoms=={1:0,2:0} and joints[0]['name']=='drawer_slide'
    assert joint_geometry(env)[1] is geoms
    env.sim.model=model('other_slide')
    assert joint_geometry(env)==({}, {})


def test_cached_facing_is_validated_and_shared_by_reference_and_execution():
    from pamm.collision_nav import navigate
    ctrl = SimpleNamespace(spawn_stands={'obj_main':dict(stand=[1., 2.], object_xy=[9., 9.])},
                           obj_pos=lambda body:np.array([1., 2.5, .9]))
    captured = []
    @contextmanager
    def reference(ctrl, goal, facing):
        captured.append(facing)
        yield {}
    for valid in (False, True):
        with patch('pamm.admitted_pose.valid_entry', return_value=valid), patch(
                'pamm.navigation_evidence.navigation_task', reference), patch(
                'pamm.collision_nav._navigate_impl', return_value=(True,1.)) as execute:
            navigate(ctrl, [1.,2.], -1.)
        actual = execute.call_args.kwargs['facing']
        if valid:
            np.testing.assert_array_equal(actual, [1.,2.5])
            np.testing.assert_array_equal(captured[-1], actual)
        else:
            assert actual is None and captured[-1] is None


def test_nested_preview_preserves_actual_navigation_distance_and_owner():
    from pamm.navigation_evidence import navigation_task
    from pamm.sim_state import preview_motion
    sim=SimpleNamespace(data=SimpleNamespace(qpos=np.zeros(2),time=0.),
        get_state=lambda:np.zeros(2),set_state=lambda _:None,forward=lambda:None)
    ctrl=SimpleNamespace(env=SimpleNamespace(sim=sim,robots=[]),on_step=lambda _:None,
        obj_pos=lambda _:np.zeros(3),_sticky_body=None)
    with patch('pamm.navigation_cost.translation_options',return_value=(None,[np.array([2.,0.])])), \
         patch('pamm.grasp_constraint.checkpoint',return_value=None), \
         patch('pamm.grasp_constraint.restore'):
        with navigation_task(ctrl,[2.,0.],None) as row:
            with preview_motion(ctrl):
                ctrl._navigation_active['actual_length']+=100.
                ctrl._navigation_records.append({'speculative':True})
            assert ctrl._navigation_active is row
            assert row['actual_length']==0.
            ctrl._navigation_active['actual_length']+=2.
            row['arrived']=True
    assert len(ctrl._navigation_records)==1
    assert ctrl._navigation_records[0]['actual_length']==2.
    assert ctrl._navigation_records[0]['path_efficiency']==1.
