import unittest
import numpy as np
from pamm_bc import valid_starts, HORIZON


class SamplingTests(unittest.TestCase):
    def test_future_bad_frame_excludes_current_good_frame(self):
        m = np.ones(25); m[10] = 0
        self.assertEqual(valid_starts(m).tolist(), [0, 11, 12, 13, 14, 15])

    def test_no_join_across_removed_bad_frame(self):
        self.assertEqual(valid_starts([1] * 9 + [0] + [1] * 9).tolist(), [])

    def test_short_episode_cannot_borrow_next_episode(self):
        self.assertEqual(valid_starts([1] * 9).tolist(), [])

    def test_no_terminal_padding(self):
        self.assertEqual(valid_starts([1] * 11).tolist(), [0, 1])

    def test_reject_invalid_mask(self):
        with self.assertRaises(ValueError): valid_starts([1, float('nan')])

    def test_random_against_brute_force(self):
        rng = np.random.default_rng(42)
        for n in range(1, 200):
            m = rng.integers(0, 2, n)
            expected = [i for i in range(n - HORIZON + 1) if m[i:i+HORIZON].all()]
            self.assertEqual(valid_starts(m).tolist(), expected)

if __name__ == '__main__': unittest.main()
