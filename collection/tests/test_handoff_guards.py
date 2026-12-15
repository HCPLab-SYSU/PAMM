import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np

from pamm.collision_nav import navigate
from pamm.motion_primitives import ArmController


class HandoffGuardsTest(unittest.TestCase):
    def test_unassisted_capture_and_follow_never_access_simulation(self):
        ctrl = SimpleNamespace(grasp_assist=False, _sticky_body="old", _sticky_grasp=("old",))
        ArmController._capture_grasp(ctrl, "object")
        self.assertIsNone(ctrl._sticky_body)
        self.assertIsNone(ctrl._sticky_grasp)
        ArmController._post_step_sticky(ctrl)

    def test_failed_drawer_navigation_cannot_reach_or_open_gripper(self):
        ctrl = Mock()
        ctrl.obj_pos.return_value = np.zeros(3)
        ctrl._drawer_stand_xy.return_value = np.array([2., 0.])
        ctrl.nav_to_xy.return_value = (False, 0.)
        ctrl._free_stand_near.return_value = np.array([1.5, 0.])
        result = ArmController.place(ctrl, "object", [2., 0., .8], home_fixture=object())
        self.assertEqual(result, "unreachable")
        ctrl.reach.assert_not_called()
        ctrl.face_target.assert_not_called()
        ctrl.open_gripper.assert_not_called()

    def test_zero_travel_fixture_arrival_is_not_treated_as_failure(self):
        # Fixture navigation is allowed to succeed with zero travel. The caller
        # must use its arrival flag, not truthiness of travelled distance.
        ctrl = Mock()
        ctrl.obj_pos.return_value = np.array([0., 0., .8])
        ctrl._drawer_stand_xy.return_value = None
        ctrl.nav_to_fixture.return_value = (True, 0.)
        ctrl.slide_open_frac.return_value = 0.
        result = ArmController.place(ctrl, "object", [.3, 0., .8],
                                     home_fixture=object(), hold_guard=lambda: False)
        self.assertEqual(result, "dropped")
        ctrl.approach_clean.assert_called_once()

    def test_rejected_empty_approach_resets_once_before_replanning(self):
        ctrl = Mock(_sticky_body=None, spawn_stands={}, _navigation_records=[], _active_decision_id=None)
        ctrl.env.sim.data.qpos = np.zeros(3)
        ctrl.env.sim.data.time = 0.
        ctrl.obj_pos.return_value = np.zeros(3)
        ctrl._base_R.return_value = np.eye(3)
        ctrl.grip_ori_report.return_value = (0., 0., 0.)
        with patch("pamm.collision_nav.facing_candidates", side_effect=lambda *a, **k:iter(())), \
                patch('pamm.navigation_prepare.reset_for_navigation', return_value=True) as reset:
            self.assertEqual(navigate(ctrl, [1., 0.], -1., facing=[2., 0.]), (False, 0.))
        reset.assert_called_once_with(ctrl)
        ctrl.drive_base_to.assert_not_called()

    def test_sink_arrival_keeps_verified_stand_without_another_creep(self):
        ctrl = Mock()
        ctrl._drawer_stand_xy.return_value = None
        ctrl.nav_to_xy.return_value = (True, 0.)
        ctrl.slide_open_frac.return_value = 0.
        fixture = object()
        with patch.dict('os.environ', {'PAMM_COLLISION_NAV': '1'}), \
                patch('pamm.navigation_cost.choose_destination_stand',
                      return_value=np.array([.48, 0.])):
            result = ArmController.place(ctrl, 'object', [0., 0., .8],
                                         home_fixture=fixture, hold_guard=lambda: False)
        self.assertEqual(result, 'dropped')
        ctrl.approach_clean.assert_not_called()
        ctrl.nav_to_fixture.assert_not_called()
        ctrl.face_target.assert_not_called()
        ctrl.close_gripper.assert_not_called()

    def test_sink_rejected_stand_never_starts_placement(self):
        ctrl = Mock()
        ctrl._drawer_stand_xy.return_value = None
        with patch.dict('os.environ', {'PAMM_COLLISION_NAV': '1'}), \
                patch('pamm.navigation_cost.choose_destination_stand', return_value=None):
            result = ArmController.place(ctrl, 'object', [0., 0., .8], home_fixture=object())
        self.assertEqual(result, 'unreachable')
        ctrl.nav_to_xy.assert_not_called()
        ctrl.approach_clean.assert_not_called()
        ctrl.close_gripper.assert_not_called()

    def test_rejected_carry_approach_never_resets_arm(self):
        ctrl = Mock(_sticky_body="object", spawn_stands={}, _navigation_records=[], _active_decision_id=None)
        ctrl.env.sim.data.qpos = np.zeros(3)
        ctrl.env.sim.data.time = 0.
        ctrl.obj_pos.return_value = np.zeros(3)
        ctrl._base_R.return_value = np.eye(3)
        with patch("pamm.collision_nav.facing_candidates", side_effect=lambda *a, **k:iter(())):
            self.assertEqual(navigate(ctrl, [1., 0.], 1., facing=[2., 0.]), (False, 0.))
        ctrl.reset_arm.assert_not_called()
