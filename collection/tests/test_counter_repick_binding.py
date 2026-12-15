"""A stage preview must re-pick from the source used by real execution."""
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np


def test_preview_replaces_old_source_with_actual_release_stand_before_repick():
    from pamm.stage_preflight import _verify_stage_motion
    old={'stand':[9.,9.], 'held_pick_qpos':{'old':1}, 'held_exit_qpos':{'old':2}}
    ctrl=SimpleNamespace(env=SimpleNamespace(fixtures={'counter':object()}),
        spawn_stands={'o0_main':old}, last_release={'released':True},
        _planned_pick_route={'body':'o0_main','grasp_stand':[9.,9.]},
        obj_pos=lambda body:np.array([.5,0.,0.]) if body=='mobilebase0_base' else np.array([0.,0.,1.]),
        retreat_from_fixture=lambda:None, nav_to_xy=lambda *a,**k:(True,1.))
    calls=[]
    def pick(*a,**k):
        calls.append(1)
        if len(calls)==1:
            assert ctrl.spawn_stands['o0_main'] is old
        else:
            entry=ctrl.spawn_stands['o0_main']
            assert entry['stand']==[.5,0.]
            assert entry['object_xy']==[0.,0.]
            assert entry['pose_signature']=={'current_release':True}
            assert 'held_pick_qpos' not in entry and 'held_exit_qpos' not in entry
            assert ctrl._planned_pick_route is None
        return True,.1
    ctrl.pick=pick
    with patch('pamm.stage_preflight.place_on_counter',return_value=None), \
         patch('pamm.admitted_pose.signature',return_value={'current_release':True}), \
         patch('pamm.navigation_prepare.reset_for_navigation', return_value=True) as prepare, \
         patch('pamm.navigation_cost.choose_destination_stand',return_value=np.array([1.,1.])):
        assert _verify_stage_motion(ctrl,'o0_main',np.array([0.,0.,1.]),np.array([.5,0.]),
            None,lambda _:'counter',np.array([1.,1.,1.]),None)[0]
    prepare.assert_called_once_with(ctrl)
    assert len(calls)==2
