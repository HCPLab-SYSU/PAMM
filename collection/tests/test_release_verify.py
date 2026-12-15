import unittest
import os
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np
from pamm.release_verify import classify_release, confirmed_detached_support


def test_detached_support_requires_matching_release_and_current_physical_evidence():
    from types import SimpleNamespace
    from unittest.mock import patch
    for released, body, sticky, contacts, supported, expected in (
            (True, 'o0_main', None, 0, True, True),
            (None, 'o0_main', None, 0, True, False),
            (False, 'o0_main', None, 0, True, False),
            (True, 'o1_main', None, 0, True, False),
            (True, 'o0_main', 'o0_main', 0, True, False),
            (True, 'o0_main', None, 1, True, False),
            (True, 'o0_main', None, 0, False, False)):
        ctrl = SimpleNamespace(_sticky_body=sticky, last_release=dict(body=body, released=released))
        with patch('pamm.release_verify.gripper_contacts', return_value=contacts), \
             patch('pamm.release_verify.support_evidence', return_value=supported):
            assert confirmed_detached_support(ctrl, 'o0_main') is expected


class ReleaseClassificationTest(unittest.TestCase):
    def test_supported_counter_release_avoids_unnecessary_cabinet_lift(self):
        from pamm.release_verify import release_and_verify
        for contacts,supported,sticky,expected_lift in (
                (0,True,None,False),(1,True,None,True),
                (0,False,None,True),(0,True,'o0_main',True)):
            with self.subTest(contacts=contacts,supported=supported,sticky=sticky):
                ctrl=SimpleNamespace(_sticky_body=sticky,eef=lambda:np.array([0.,0.,1.]),
                    obj_pos=lambda _:np.array([0.,0.,.9]),open_gripper=Mock(),
                    _step=Mock(),reach=Mock())
                with patch('pamm.release_verify.gripper_contacts',return_value=contacts), \
                     patch('pamm.release_verify.support_evidence',return_value=supported):
                    release_and_verify(ctrl,'o0_main',stop_when_supported=True,verbose=False)
                self.assertEqual(ctrl.reach.called,expected_lift)
                if not expected_lift:
                    self.assertTrue(ctrl.last_release['released'])
                    self.assertEqual(ctrl.last_release['withdrawal'],'already_separated_and_supported')

    def test_regular_container_release_retains_lift(self):
        from pamm.release_verify import release_and_verify
        ctrl=SimpleNamespace(_sticky_body=None,eef=lambda:np.array([0.,0.,1.]),
            obj_pos=lambda _:np.array([0.,0.,.9]),open_gripper=Mock(),_step=Mock(),reach=Mock())
        with patch('pamm.release_verify.gripper_contacts',return_value=0):
            release_and_verify(ctrl,'o0_main',verbose=False)
        ctrl.reach.assert_called_once()

    @unittest.skipUnless(os.environ.get('PAMM_RUN_SIM_TESTS') == '1', 'requires collection runtime')
    def test_putdown_never_recloses_after_uncertain_release(self):
        from pamm.scene_setup import _safe_putdown
        ctrl = SimpleNamespace(_sticky_body=None, obj_pos=lambda body: np.array([0., 0., 1.]),
                               place=Mock(), last_release=dict(body='o0_main', released=None))
        for result in (True, False):
            with patch('pamm.release_verify.finish_open_release', return_value=result), \
                 patch('pamm.placement_geometry.counter_placement_clear', return_value=True):
                self.assertIs(_safe_putdown(SimpleNamespace(), ctrl, 'o0_main', 1.), result)
        ctrl.place.assert_not_called()

    def test_supported_separated_object_needs_no_extra_motion(self):
        from pamm.release_verify import finish_open_release
        ctrl = SimpleNamespace(_sticky_body=None, _step=Mock())
        with patch('pamm.release_verify.gripper_contacts', return_value=0), \
             patch('pamm.release_verify.support_evidence', return_value=True):
            self.assertTrue(finish_open_release(ctrl, 'o0_main'))
        ctrl._step.assert_not_called()
        self.assertIs(ctrl.last_release['released'], True)

    def test_unsupported_hook_cannot_be_called_released(self):
        from pamm.release_verify import finish_open_release
        ctrl = SimpleNamespace(_sticky_body=None, _step=Mock())
        with patch('pamm.release_verify.gripper_contacts', return_value=3), \
             patch('pamm.release_verify.support_evidence', return_value=False):
            self.assertFalse(finish_open_release(ctrl, 'o0_main'))
        ctrl._step.assert_not_called()

    def test_inside_but_still_attached_is_not_released(self):
        self.assertIs(classify_release([0, 0, .12], [0, 0, .12], 6), False)
        self.assertIs(classify_release([0, 0, .12], [0, 0, .12], 0, sticky=True), False)

    def test_supported_object_can_still_touch_open_fingers(self):
        self.assertIs(classify_release([0, 0, .12], [.001, .002, 0], 2), True)

    def test_blocked_retreat_is_unknown(self):
        self.assertIsNone(classify_release([0, 0, .002], [0, 0, 0], 3))

    def test_falling_or_sliding_does_not_mean_held(self):
        self.assertIs(classify_release([0, 0, .12], [0, 0, -.2], 0), True)
        self.assertIs(classify_release([0, 0, .12], [.2, 0, 0], 0), True)

    def test_separated_without_retreat_is_released(self):
        self.assertIs(classify_release([0, 0, .002], [0, 0, -.02], 0), True)

    def test_uncertain_motion_does_not_pass(self):
        self.assertIsNone(classify_release([0, 0, .12], [.2, 0, 0], 3))
        self.assertIsNone(classify_release([0, 0, np.nan], [0, 0, 0], 0))


if __name__ == '__main__':
    unittest.main()
