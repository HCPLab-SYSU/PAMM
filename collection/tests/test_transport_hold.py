from types import SimpleNamespace
import unittest
import numpy as np
from pamm.transport_hold import target, capture, observe, TransportDrift, limit_base_motion


class TransportHoldTest(unittest.TestCase):
    def ctrl(self):
        position = np.array([.3, 0., 1.3])
        return SimpleNamespace(eef=lambda:position.copy(), position=position,
            obj_pos=lambda _:np.zeros(3), _base_R=lambda:np.eye(3),
            env=SimpleNamespace(sim=SimpleNamespace(data=SimpleNamespace(
                get_site_xmat=lambda _:np.eye(3), time=0.))))

    def test_waypoints_never_adopt_accumulated_drift(self):
        ctrl = self.ctrl()
        original, _ = target(ctrl, 'o1_main')
        for _ in range(56):
            ctrl.position[2] -= .004
            np.testing.assert_array_equal(target(ctrl, 'o1_main')[0], original)
        capture(ctrl, 'o1_main', 'verified_tuck')
        np.testing.assert_array_equal(target(ctrl, 'o1_main')[0], ctrl.position)

    def test_sustained_drift_stops_and_latches(self):
        ctrl = self.ctrl()
        target(ctrl, 'o1_main')
        for _ in range(9):
            observe(ctrl, .06, .01)
        with self.assertRaises(TransportDrift):
            observe(ctrl, .06, .01)
        with self.assertRaises(TransportDrift):
            observe(ctrl, 0., 0.)
        ctrl._transport_anchor = None
        from pamm.behavior_evidence import collect
        self.assertTrue(collect(ctrl, {})['rejected'])

    def test_short_tracking_error_is_not_a_stop(self):
        ctrl = self.ctrl()
        target(ctrl, 'o1_main')
        for _ in range(30):
            observe(ctrl, .06, .01)
            observe(ctrl, .01, .01)
        self.assertIsNone(ctrl._transport_anchor['stop'])

    def test_large_or_invalid_error_stops_immediately(self):
        for error in (.11, float('nan')):
            ctrl = self.ctrl()
            target(ctrl, 'o1_main')
            with self.assertRaises(TransportDrift):
                observe(ctrl, error, 0.)

    def test_arm_error_slows_base_without_changing_arm_or_gripper(self):
        ctrl = SimpleNamespace(bb0=7, bb1=10)
        action = np.ones(12)
        limit_base_motion(ctrl, action, .06, .01)
        np.testing.assert_array_equal(action[7:10], np.zeros(3))
        np.testing.assert_array_equal(action[:7], np.ones(7))
