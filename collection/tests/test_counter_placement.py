from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from pamm.counter_placement import counter_eef_target, navigate_to_counter, finish_counter_release


class CounterPlacementTest(unittest.TestCase):
    def test_counter_release_does_not_accept_remaining_finger_contact(self):
        ctrl=SimpleNamespace(_sticky_body=None,last_release={'released':True})
        with patch('pamm.release_verify.gripper_contacts',return_value=1), \
             patch('pamm.release_verify.finish_open_release',return_value=True) as withdraw:
            self.assertFalse(finish_counter_release(ctrl,'o0_main'))
        withdraw.assert_called_once()
        self.assertIsNone(ctrl.last_release['released'])

    def test_counter_release_keeps_already_separated_object(self):
        ctrl=SimpleNamespace(_sticky_body=None,last_release={'released':True})
        with patch('pamm.release_verify.gripper_contacts',return_value=0), \
             patch('pamm.release_verify.support_evidence',return_value=True), \
             patch('pamm.release_verify.finish_open_release') as withdraw:
            self.assertTrue(finish_counter_release(ctrl,'o0_main'))
        withdraw.assert_not_called()

    def test_detached_but_unsupported_object_is_not_a_finished_counter_release(self):
        ctrl=SimpleNamespace(_sticky_body=None,last_release={'released':True})
        with patch('pamm.release_verify.gripper_contacts',return_value=0), \
             patch('pamm.release_verify.support_evidence',return_value=False), \
             patch('pamm.release_verify.finish_open_release',return_value=False):
            self.assertFalse(finish_counter_release(ctrl,'o0_main'))

    def test_carried_geometry_can_select_a_safe_alternative(self):
        commands=[]
        ctrl=SimpleNamespace(obj_pos=lambda _:np.zeros(3),
            retreat_from_fixture=lambda:commands.append('retreat'),
            nav_to_xy=lambda stand,**kw:(commands.append(stand.tolist()) or True,2.))
        preferred=np.array([1.,0.])
        alternatives=[np.array([1.01,0.]),np.array([1.3,0.])]
        def routes(ctrl,stand,facing,failures):
            return None, [stand] if stand[0]>1.2 else None
        with patch('pamm.navigation_cost.destination_stands',return_value=alternatives), \
             patch('pamm.navigation_cost.approach_options',side_effect=routes):
            self.assertEqual(navigate_to_counter(ctrl,np.array([1.5,0.,1.]),preferred),(True,2.))
        self.assertEqual(commands,['retreat',[1.3,0.]])
        self.assertEqual(len(ctrl.last_stage_destination['candidates']),2)

    def test_rejected_stands_do_not_execute_navigation(self):
        ctrl=SimpleNamespace(obj_pos=lambda _:np.zeros(3),retreat_from_fixture=lambda:None)
        with patch('pamm.navigation_cost.destination_stands',return_value=[]), \
             patch('pamm.navigation_cost.approach_options',return_value=(None,None)):
            self.assertEqual(navigate_to_counter(ctrl,np.array([2.,0.,1.]),np.array([1.5,0.])),(False,0.))

    def test_off_centre_grasp_targets_object_and_keeps_bottom_above_table(self):
        fixture=SimpleNamespace(get_ext_sites=lambda **kw:np.array([[0.,0.,.92],[3.,1.,.92]]))
        object_position=np.array([1.,2.,1.3])
        eef=np.array([.96,2.03,1.41])
        bottom=[1.16]
        ctrl=SimpleNamespace(env=SimpleNamespace(fixtures={'counter':fixture}),
            obj_pos=lambda _:object_position,eef=lambda:eef,_obj_z_abs=lambda _:(bottom[0],1.5))
        target=np.array([2.,.5,1.058])
        goal=counter_eef_target(ctrl,'a_main',target,lambda _:'counter')
        translation=(goal+[0.,0.,.01])-eef
        np.testing.assert_allclose((object_position+translation)[:2],target[:2])
        self.assertAlmostEqual(bottom[0]+translation[2],.928)
        # Tilt/base rotation changes the attachment offset; recompute, not cache.
        eef[:2]=[1.02,1.95]
        bottom[0]=1.14
        goal=counter_eef_target(ctrl,'a_main',target,lambda _:'counter')
        translation=(goal+[0.,0.,.01])-eef
        np.testing.assert_allclose((object_position+translation)[:2],target[:2])
        self.assertAlmostEqual(bottom[0]+translation[2],.928)

    def test_missing_support_has_no_target(self):
        self.assertIsNone(counter_eef_target(None,'a_main',np.zeros(3),lambda _:None))
