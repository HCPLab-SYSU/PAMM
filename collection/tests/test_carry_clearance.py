from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch
import unittest
from pamm.carry_clearance import verified_tuck, CarryClearanceError
from pamm.furniture_guard import FurnitureDisturbance


class CarryGuardTest(unittest.TestCase):
    def setUp(self):
        capture = patch('pamm.transport_hold.capture')
        capture.start()
        self.addCleanup(capture.stop)
        self.obstacles = patch('pamm.carry_clearance.robot_obstacle_penetration', return_value=0.)
        self.obstacles.start()
        self.addCleanup(self.obstacles.stop)

    def ctrl(self):
        return SimpleNamespace(env=SimpleNamespace(objects={}, fixtures={}, step=lambda _: None), on_step=None)

    def test_rejected_previews_do_not_execute_live_motion(self):
        ctrl = self.ctrl()
        with patch('pamm.carry_clearance.preview_motion', side_effect=lambda _: nullcontext()), \
             patch('pamm.carry_clearance.carry_cycle', return_value=.3) as cycle, \
             patch('pamm.carry_clearance.object_arm_penetration', return_value=-.03):
            with self.assertRaisesRegex(CarryClearanceError, 'unavailable'):
                verified_tuck(ctrl, 'o0_main')
        self.assertEqual(cycle.call_count, 2)
        self.assertNotIn('actual', ctrl.last_carry_clearance)

    def test_retreat_fallback_must_pass_before_one_live_execution(self):
        ctrl = self.ctrl()
        with patch('pamm.carry_clearance.preview_motion', side_effect=lambda _: nullcontext()), \
             patch('pamm.carry_clearance.carry_cycle', return_value=.3) as cycle, \
             patch('pamm.carry_clearance.object_arm_penetration', side_effect=[-.03, 0., 0.]):
            self.assertEqual(verified_tuck(ctrl, 'o0_main'), .3)
        self.assertEqual([c.args[1] for c in cycle.call_args_list], [False, True, True])
        self.assertTrue(ctrl.last_carry_clearance['actual']['retreat_first'])

    def test_actual_collision_is_not_retried(self):
        ctrl = self.ctrl()
        with patch('pamm.carry_clearance.preview_motion', side_effect=lambda _: nullcontext()), \
             patch('pamm.carry_clearance.carry_cycle', return_value=.3) as cycle, \
             patch('pamm.carry_clearance.object_arm_penetration', side_effect=[0., -.03]):
            with self.assertRaisesRegex(CarryClearanceError, 'actual_object_arm_collision'):
                verified_tuck(ctrl, 'o0_main')
        self.assertEqual(cycle.call_count, 2)
        self.assertIsNone(ctrl.on_step)

    def test_upper_arm_furniture_contact_selects_retreat(self):
        ctrl = self.ctrl()
        with patch('pamm.carry_clearance.preview_motion', side_effect=lambda _: nullcontext()), \
             patch('pamm.carry_clearance.carry_cycle', return_value=.3) as cycle, \
             patch('pamm.carry_clearance.object_arm_penetration', return_value=0.), \
             patch('pamm.carry_clearance.robot_obstacle_penetration', side_effect=[-.004, -.004, 0., 0., 0.]):
            verified_tuck(ctrl,'o1_main')
        self.assertEqual([c.args[1] for c in cycle.call_args_list], [False,True,True])
        self.assertEqual(ctrl.last_carry_clearance['previews'][0]['reason'],'robot_obstacle_collision')

    def test_furniture_preview_rejection_still_checks_existing_retreat_candidate(self):
        ctrl = self.ctrl()
        ctrl._furniture_watch = {'latch': {'joint': 'cabinet_hinge'}}
        with patch('pamm.carry_clearance.preview_motion', side_effect=lambda _: nullcontext()), \
             patch('pamm.carry_clearance.carry_cycle',
                   side_effect=[FurnitureDisturbance('cabinet_contact'), .3, .3]) as cycle, \
             patch('pamm.carry_clearance.object_arm_penetration', return_value=0.):
            verified_tuck(ctrl, 'o0_main')
        self.assertEqual([c.args[1] for c in cycle.call_args_list], [False, True, True])
        self.assertEqual(ctrl.last_carry_clearance['previews'][0]['furniture']['joint'], 'cabinet_hinge')
