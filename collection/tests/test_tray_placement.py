from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from pamm.tray_placement import verified_place, seat_before_release


class TraySeatingTest(unittest.TestCase):
    def run_descent(self, bottom, movable=True, supported=True):
        position = np.array([0., 0., bottom])
        actions = []
        def step(target, grip):
            actions.append(target.copy())
            if movable:
                position[:] = target
        ctrl = SimpleNamespace(env=object(), eef=lambda: position.copy(), _step=step)
        points = lambda *args: position + np.array([[-.02,-.02,0],[.02,-.02,0],[.02,.02,.1]])
        frame = (np.zeros(3),np.eye(3),None,None,0.)
        with patch('pamm.tray_placement.tray_frame',return_value=frame), \
             patch('pamm.tray_placement.collision_points',side_effect=points), \
             patch('pamm.tray_geometry.support_height',return_value=0. if supported else None), \
             patch('pamm.tray_geometry.supported_positions',return_value=iter(())):
            result = seat_before_release(ctrl,'o0',lambda: True)
        return result,actions

    def test_measured_descent_stops_above_floor(self):
        result,actions = self.run_descent(.055)
        self.assertTrue(result['passed'])
        self.assertGreater(len(actions),1)
        self.assertTrue(all(target[2]>=.004 for target in actions))
        self.assertLessEqual(result['samples'][-1]['clearance'],.006)

    def test_bad_support_or_penetration_never_commands_descent(self):
        for bottom,supported in ((.05,False),(-.003,True)):
            result,actions = self.run_descent(bottom,supported=supported)
            self.assertFalse(result['passed'])
            self.assertFalse(actions)

    def test_blocked_descent_stops_without_waiting_entire_budget(self):
        result,actions = self.run_descent(.055,movable=False)
        self.assertEqual(result['reason'],'descent_stalled')
        self.assertLess(len(actions),80)


class BoundedTrayPlacementTest(unittest.TestCase):
    def ctrl(self):
        return SimpleNamespace(env=SimpleNamespace(objects={}, fixtures={}, step=lambda _: None))

    def test_failed_previews_never_execute_a_live_release(self):
        ctrl = self.ctrl()
        with patch("pamm.tray_placement.preview_motion", side_effect=lambda _: nullcontext()), \
             patch("pamm.tray_placement.place_cycle", return_value=dict(passed=False, released=False)) as cycle:
            self.assertEqual(verified_place(ctrl, "o0_main", lambda: True), "target_invalid")
        self.assertEqual(cycle.call_count, 1)
        self.assertNotIn("actual", ctrl.last_tray_placement)

    def test_height_correction_uses_measured_clearance_and_still_requires_preview(self):
        ctrl = self.ctrl()
        failed = dict(passed=False,released=True,settling_offset=[.01,-.02],
                      release_checks=[dict(floor_clearance=.045)])
        with patch('pamm.tray_placement.preview_motion',side_effect=lambda _: nullcontext()), \
             patch('pamm.tray_placement.place_cycle',side_effect=[failed,dict(passed=False)]) as cycle:
            self.assertEqual(verified_place(ctrl,'o0_main',lambda: True,height_correction=True),'target_invalid')
        self.assertEqual(cycle.call_count,2)
        self.assertAlmostEqual(cycle.call_args.kwargs['height_bias'],-.04)
        self.assertNotIn('actual',ctrl.last_tray_placement)

    def test_second_correction_is_cumulative_and_bounded(self):
        ctrl=self.ctrl()
        failed=dict(passed=False,released=True,settling_offset=[.01,-.02])
        with patch('pamm.tray_placement.preview_motion',side_effect=lambda _: nullcontext()), \
             patch('pamm.tray_placement.place_cycle',return_value=failed) as cycle:
            self.assertEqual(verified_place(ctrl,'o0_main',lambda: True,max_corrections=2),'target_invalid')
        self.assertEqual(cycle.call_count,3)
        np.testing.assert_array_equal(cycle.call_args.args[3],[.02,-.04])
        self.assertNotIn('actual',ctrl.last_tray_placement)

    def test_one_correction_preview_then_exactly_one_live_execution(self):
        ctrl = self.ctrl()
        failed = dict(passed=False, released=True, reset_ok=True, landing_centre=[.04, .05],
                      settling_offset=[-.04, -.05])
        success = dict(passed=True, released=True, reset_ok=True)
        with patch("pamm.tray_placement.preview_motion", side_effect=lambda _: nullcontext()), \
             patch("pamm.tray_placement.place_cycle", side_effect=[failed, success, success]) as cycle:
            self.assertIsNone(verified_place(ctrl, "o0_main", lambda: True))
        self.assertEqual(cycle.call_count, 3)
        self.assertEqual(ctrl.last_tray_placement["previews"][1]["offset"], [-.04, -.05])
        self.assertTrue(ctrl.last_tray_placement["actual"]["passed"])

    def test_actual_released_failure_is_not_retried(self):
        ctrl = self.ctrl()
        with patch("pamm.tray_placement.preview_motion", side_effect=lambda _: nullcontext()), \
             patch("pamm.tray_placement.place_cycle", side_effect=[dict(passed=True),
                   dict(passed=False, released=True)]) as cycle:
            self.assertIsNone(verified_place(ctrl, "o0_main", lambda: True))
        self.assertEqual(cycle.call_count, 2)
        self.assertFalse(ctrl.last_tray_placement["actual"]["passed"])
