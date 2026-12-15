import unittest
import numpy as np
from pamm.placement_geometry import separated, supported


class PlacementGeometryTest(unittest.TestCase):
    def test_diagonal_overlap_that_centre_distance_misses(self):
        a = np.array([[-.1, -.1], [.1, .1]])
        b = a + [.18, .18]
        self.assertGreater(np.linalg.norm([.18, .18]), .24)
        self.assertFalse(separated(a, b))

    def test_separation_along_either_axis(self):
        a = np.array([[-.1, -.1], [.1, .1]])
        self.assertTrue(separated(a, a + [.25, 0]))
        self.assertTrue(separated(a, a + [0, -.25]))
        self.assertFalse(separated(a, a + [.22, 0]))

    def test_different_sizes_and_offset_origins(self):
        a = np.array([[0, 0], [.44, .28]])
        b = np.array([[.49, .10], [.55, .18]])
        self.assertTrue(separated(a, b))
        self.assertFalse(separated(a, b - [.10, 0]))

    def test_box_cannot_bridge_two_counters(self):
        def counter_at(p):
            return "left" if p[0] < .5 else "right"
        self.assertFalse(supported(np.array([[.3, 0], [.7, .2]]), counter_at))
        self.assertTrue(supported(np.array([[.1, 0], [.3, .2]]), counter_at))


if __name__ == '__main__':
    unittest.main()
