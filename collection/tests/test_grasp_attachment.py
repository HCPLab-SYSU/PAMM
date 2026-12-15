import unittest
import numpy as np
from pamm.grasp_attachment import capture, follow


class GraspAttachmentTest(unittest.TestCase):
    def test_attachment_does_not_snap_an_off_center_grasp(self):
        hand = np.array([1., 2., 1.2])
        obj = hand + [.028, -.009, -.086]
        pose = capture(hand, np.eye(3), obj, np.eye(3))
        position, rotation = follow(hand, np.eye(3), *pose)
        np.testing.assert_allclose(position, obj, atol=1e-12)
        np.testing.assert_allclose(rotation, np.eye(3))

    def test_rotating_hand_preserves_relative_pose(self):
        pose = capture([0, 0, 0], np.eye(3), [.03, 0, -.08], np.eye(3))
        quarter_turn = np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]])
        position, rotation = follow([1, 2, 3], quarter_turn, *pose)
        np.testing.assert_allclose(position, [1, 2.03, 2.92])
        np.testing.assert_allclose(rotation, quarter_turn)
