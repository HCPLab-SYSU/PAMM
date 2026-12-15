from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
from pamm.object_travel import ObjectTravel


def setup():
    xy = np.zeros(3)
    ctrl = SimpleNamespace(obj_pos=lambda _: xy, env=SimpleNamespace(sim=SimpleNamespace(
        data=SimpleNamespace(qpos=np.zeros(3)))), _active_decision_id='d0')
    planner = SimpleNamespace(decisions=[], specs={'a':{},'b':{}}, placed_attempts=set(),
        place_deferred={}, progress_epoch=0, home=lambda _:False,
        route=Mock(side_effect=lambda n:dict(cost=2. if n=='a' else 4.)))
    ctrl._live_planner = planner
    nav = ObjectTravel(ctrl, ['a','b'], position_reader=lambda:xy[:2].copy())
    def step(distance):
        nav.before()
        xy[0] += distance
        return nav.after()
    return ctrl, planner, nav, step


def test_stage_repick_and_recovery_belong_to_object_not_latest_request():
    ctrl, planner, nav, step = setup()
    nav.operation('stage','a'); step(2.)
    nav.operation('navigation_prepare','robot'); step(1.)
    nav.operation('place','b'); step(4.)
    ctrl._active_decision_id='b_request'
    nav.operation('recovery','a'); step(1.)
    nav.operation('place_from_stage','a'); step(2.)
    result=nav.summary({'a':True,'b':True})
    assert result['items']['a']['actual_length']==6.
    assert result['items']['b']['actual_length']==4.
    assert result['total_length']==10.
    planner.route.assert_not_called()


def test_zero_frame_rejection_records_no_motion():
    ctrl, planner, nav, step = setup()
    nav.operation('stage','a')
    nav.operation('place','b'); step(4.)
    assert 'a' not in nav.items
    assert nav.summary({'a':False,'b':True})['items']['a']['actual_length']==0.
