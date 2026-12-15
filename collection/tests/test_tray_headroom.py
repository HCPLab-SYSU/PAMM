import unittest
from types import SimpleNamespace
import numpy as np
from pamm.placement_geometry import overhead_clear, fixture_bounds, tray_sampling_regions


class TrayHeadroomTest(unittest.TestCase):
    def test_edge_region_survives_central_cabinet(self):
        fixture = SimpleNamespace(pos=np.array([0, 0, .5]), rot=0)
        regions = {"top": dict(size=[3, .6], offset=[0, 0, .5])}
        obstacles = [np.array([[-.4, -.3, 1.3], [.4, .3, 2]])]
        choices = tray_sampling_regions(fixture, regions, obstacles)
        self.assertTrue(choices)
        for choice in choices:
            self.assertGreaterEqual(abs(choice["offset"][0]), .65)
            self.assertEqual(choice["size"], (.54, .54))

    def test_rotated_fully_covered_region_has_no_choice(self):
        fixture = SimpleNamespace(pos=np.array([2, 3, .5]), rot=np.pi/2)
        regions = {"top": dict(size=[2, .6], offset=[0, 0, .5])}
        self.assertEqual(tray_sampling_regions(fixture, regions,
                         [np.array([[1.6, 1.9, 1.3], [2.4, 4.1, 2]])]), [])

    def test_structural_fixture_without_sites_has_rotated_bounds(self):
        def missing(**kwargs):
            raise ValueError
        fixture = SimpleNamespace(name="wall", size=[2, .2, 3], pos=[1, 2, 1.5],
                                  rot=np.pi/2, get_ext_sites=missing)
        np.testing.assert_allclose(fixture_bounds(fixture), [[.9, 1, 0], [1.1, 3, 3]])

    def test_cabinet_above_tray_is_rejected(self):
        surface = [[0, 0, 0], [1, 1, 1]]
        self.assertFalse(overhead_clear(surface, [[[0, 0, 1.4], [1, 1, 2]]]))
        self.assertTrue(overhead_clear(surface, [[[0, 0, 2.4], [1, 1, 2.6]]]))

    def test_side_asset_and_support_below_do_not_block(self):
        self.assertTrue(overhead_clear([[0, 0, 0], [1, 1, 1]],
                        [[[2, 0, 1.2], [3, 1, 2]], [[0, 0, 0], [1, 1, .99]]]))

    def test_surface_must_fit_full_sampling_footprint(self):
        self.assertFalse(overhead_clear([[0, 0, 0], [.3, 1, 1]], []))
