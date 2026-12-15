import unittest
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
from pamm.motion_primitives import ArmController


class EmptyApproachTest(unittest.TestCase):
    def test_empty_approach_uses_recordable_motion_and_requested_distance(self):
        ctrl = SimpleNamespace(face_target=Mock(), reset_arm=Mock(return_value=True),
            obj_pos=lambda name: np.zeros(3), _base_R=lambda: np.eye(3),
            base_penetration=lambda: 0., _creep_forward=Mock())
        ArmController.approach_clean(ctrl, [.6, 0.], min_dist=.4)
        self.assertAlmostEqual(ctrl._creep_forward.call_args.args[0], .2)
        self.assertEqual(ctrl._creep_forward.call_args.kwargs,
                         dict(grip=-1., pen_tol=-.012, relative_gates=True))
        self.assertTrue(ctrl._last_reset_ok)

    def test_already_close_does_not_drive(self):
        ctrl = SimpleNamespace(face_target=Mock(), reset_arm=Mock(return_value=False),
            obj_pos=lambda name: np.zeros(3), _base_R=lambda: np.eye(3),
            base_penetration=lambda: 0., _creep_forward=Mock())
        ArmController.approach_clean(ctrl, [.3, 0.], min_dist=.4)
        ctrl._creep_forward.assert_not_called()
        self.assertFalse(ctrl._last_reset_ok)
