"""A narrow corridor can require turning at a wider point away from the goal."""
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from pamm.collision_nav import facing_candidates, free_turn_points


def fake_planners(local_turn=False, blocked=None):
    made=[]
    def factory(ctrl,goal,**kw):
        base=np.asarray(kw.get('at_xy',[0.,0.]))
        goal=np.asarray(goal)
        planner=SimpleNamespace(base=base,goal=goal,qpos=kw.get('qpos_override'),
            model=SimpleNamespace(body_name2id=lambda _:0),
            fk=SimpleNamespace(xmat=np.eye(3).reshape(1,9)),
            lo=np.zeros(2),res=1.,grid=np.array([[True],[True],[False]]))
        planner.turn_clear=lambda _:local_turn or base[1]>2.
        planner.exact_clear=lambda _:blocked!='endpoint'
        planner.plan=lambda:None if ((blocked=='prefix' and goal[1]>2.) or
            (blocked=='suffix' and kw.get('yaw_offset'))) else [goal]
        made.append(kw)
        return planner
    return factory,made


def test_remote_free_space_turn_is_checked_after_local_turns_fail():
    factory,made=fake_planners()
    pose=np.zeros(8)
    with patch('pamm.collision_nav.TranslationPlanner',side_effect=factory):
        candidates=list(facing_candidates(object(),[1.,0.],[0.,0.],qpos_override=pose,held_body='o3_main'))
    assert candidates, 'Local blocked turns must not hide a reachable wider turning area'
    np.testing.assert_allclose(candidates[0]['preparation'],[.5,2.5])
    assert all(k.get('qpos_override') is pose and k.get('held_body')=='o3_main' for k in made)


def test_no_extra_search_when_local_turn_works():
    factory,made=fake_planners(local_turn=True)
    with patch('pamm.collision_nav.TranslationPlanner',side_effect=factory):
        candidates=list(facing_candidates(object(),[1.,0.],[0.,0.]))
    assert candidates
    assert not any(np.asarray(k.get('at_xy',[0.,0.]))[1]>2. for k in made)


def test_free_turn_requires_both_connected_translation_legs():
    for blocked in ('prefix','suffix'):
        factory,_=fake_planners(blocked=blocked)
        with patch('pamm.collision_nav.TranslationPlanner',side_effect=factory):
            assert not list(facing_candidates(object(),[1.,0.],[0.,0.]))


def test_blocked_endpoint_skips_all_preparation_search():
    factory,made=fake_planners(blocked='endpoint')
    failures=[]
    with patch('pamm.collision_nav.TranslationPlanner',side_effect=factory), \
            patch('pamm.collision_nav.free_turn_points') as fallback:
        assert not list(facing_candidates(object(),[1.,0.],[0.,0.],failures=failures))
    assert len(made)==2
    assert failures[0]['stage']=='target_pose'
    fallback.assert_not_called()


def test_fallback_budget_and_spatial_diversity_are_bounded():
    origin=SimpleNamespace(grid=np.zeros((50,50),bool),lo=np.zeros(2),res=.08,base=np.zeros(2))
    points=list(free_turn_points(origin,[1.,1.]))
    assert len(points)==16
    assert all(np.linalg.norm(a-b)>=.5 for i,a in enumerate(points) for b in points[i+1:])
