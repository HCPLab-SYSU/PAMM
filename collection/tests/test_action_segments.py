import unittest
import numpy as np
from pamm.action_segments import frame_segment_ids


class SegmentEncodingTest(unittest.TestCase):
    def test_recovery_id_is_not_unlabelled_frame_or_next_plan_action(self):
        segments = [dict(i=0, kind="stage", t0=0, t1=3, segment_id=0),
                    dict(i=-1, kind="recovery", t0=3, t1=5, segment_id=1),
                    dict(i=1, kind="place", t0=5, t1=7, segment_id=2)]
        np.testing.assert_array_equal(frame_segment_ids(segments, 7), [0, 0, 0, 1, 1, 2, 2])

    def test_zero_motion_recovery_does_not_steal_frames(self):
        segments = [dict(i=0, t0=0, t1=4), dict(i=-1, t0=4, t1=4)]
        np.testing.assert_array_equal(frame_segment_ids(segments, 4), [0, 0, 0, 0])

    def test_missing_prefix_stays_unlabelled(self):
        np.testing.assert_array_equal(frame_segment_ids([dict(i=-1, t0=2, t1=4)], 4), [-1, -1, 0, 0])

    def test_invalid_metadata_is_rejected(self):
        with self.assertRaises(ValueError):
            frame_segment_ids([dict(i=0, t0=3, t1=2)], 4)
        with self.assertRaises(ValueError):
            frame_segment_ids([dict(i=0, t0=0, t1=4, segment_id=9)], 4)
