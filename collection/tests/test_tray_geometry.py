import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from pamm.tray_geometry import contained


class TrayFootprintTest(unittest.TestCase):
    def test_narrow_supported_gap_between_uniform_samples_is_considered(self):
        from pamm.tray_geometry import supported_positions
        from pamm.placement_geometry import separated
        env=SimpleNamespace(objects={'o0':None,'o1':None,'c_tray':None})
        frame=(np.zeros(3),np.eye(3),np.array([[-.2,-.2,0],[.2,.2,.02]]),
               np.array([[-.18,-.18],[.18,.18]]),0.)
        occupant=np.array([[-.06,-.16,0],[.048,.16,.1]])
        relative=np.array([[-.05,-.05],[.05,.05]])
        def supported(_env,footprint,*args,**kwargs):
            return .073<=footprint[0,0] and footprint[1,0]<=.176
        with patch('pamm.tray_geometry.collision_points',return_value=occupant), \
             patch('pamm.tray_geometry.floor_supported',side_effect=supported):
            point=next(supported_positions(env,'o1',relative,np.zeros(2),frame=frame),None)
            self.assertIsNotNone(point)
            self.assertTrue(separated(relative+point,occupant[:,:2],gap=.025))
            self.assertTrue(supported(env,relative+point))

    def test_correction_must_fit_release_and_final_poses_together(self):
        from pamm.tray_geometry import settled_placement_offset
        env=SimpleNamespace(objects={'o1':None,'c_tray':None})
        frame=(np.zeros(3),np.eye(3),np.array([[-.2,-.2,0],[.2,.2,.02]]),
               np.array([[-.18,-.18],[.18,.18]]),0.)
        final=np.array([[-.05,.10,0],[.05,.25,.1]])
        release=np.array([[-.05,-.17],[.05,-.17],[.05,.02],[-.05,.02]])
        with patch('pamm.tray_geometry.tray_frame',return_value=frame), \
             patch('pamm.tray_geometry.collision_points',return_value=final), \
             patch('pamm.tray_geometry.floor_supported',return_value=True):
            self.assertIsNotNone(settled_placement_offset(env,'o1'))
            # Settled-only translation would push the pre-release shape off
            # the opposite edge. No common translation fits this 42cm sweep.
            self.assertIsNone(settled_placement_offset(env,'o1',release_outline=release))

    def test_overhanging_object_is_not_homed_by_its_center(self):
        self.assertFalse(contained([[-.12, -.05], [.12, .05]], [[-.1, -.1], [.1, .1]]))

    def test_rotated_projection_must_fit_both_axes(self):
        self.assertFalse(contained([[-.08, -.08], [.08, .08]], [[-.18, -.06], [.18, .06]]))
        self.assertTrue(contained([[-.1, -.03], [.1, .03]], [[-.18, -.06], [.18, .06]]))

    def test_settling_correction_respects_occupant_and_round_floor(self):
        from pamm.tray_geometry import settled_placement_offset
        from pamm.placement_geometry import separated
        env = SimpleNamespace(objects={'o0': None, 'o1': None, 'c_tray': None})
        frame = (np.zeros(3), np.eye(3), np.array([[-.3,-.3,-.01],[.3,.3,.02]]),
                 np.array([[-.28,-.28],[.28,.28]]), 0.)
        points = {'o0': np.array([[-.07,-.07,0],[.07,.07,.1]]),
                  'o1': np.array([[.21,.13,0],[.35,.27,.1]])}
        def supported(_env, footprint, *args, outline=None):
            return bool(np.all(np.linalg.norm(outline,axis=1) <= .28))
        with patch('pamm.tray_geometry.tray_frame',return_value=frame), \
             patch('pamm.tray_geometry.collision_points',side_effect=lambda _, n: points[n]), \
             patch('pamm.tray_geometry.floor_supported',side_effect=supported):
            delta = settled_placement_offset(env,'o1')
            self.assertIsNotNone(delta)
            landed = points['o1'][:,:2]+delta
            self.assertTrue(separated(landed,points['o0'][:,:2],gap=.025))
            self.assertTrue(supported(env,landed,outline=landed))
            self.assertGreater(np.linalg.norm(landed.mean(0)),.1)


def _bar(start, end, width, height=.03, samples=12):
    """Collision points of a thin bar (e.g. a skewer) lying from start to end."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    normal = np.array([-(end - start)[1], (end - start)[0]]) / np.linalg.norm(end - start) * width / 2
    rows = []
    for t in np.linspace(0, 1, samples):
        for side in (-1, 1):
            for z in (0., height):
                rows.append(np.r_[start + t * (end - start) + side * normal, z])
    return np.array(rows)


class TrayOutlineTest(unittest.TestCase):
    """Check occupancy and settled clearance against tray outlines."""
    FRAME = (np.zeros(3), np.eye(3), np.array([[-.2, -.2, 0], [.2, .2, .033]]),
             np.array([[-.18, -.18], [.18, .18]]), 0.)

    def test_outline_gap_measures_separation_and_overlap(self):
        from pamm.tray_geometry import outline, outline_gap
        square = outline(np.array([[0, 0], [.1, 0], [.1, .1], [0, .1]]))
        self.assertAlmostEqual(outline_gap(square, square + [.15, 0]), .05)
        self.assertAlmostEqual(outline_gap(square, square + [.08, 0]), -.02)

    def test_a_diagonal_skewer_leaves_the_rest_of_the_tray_usable(self):
        from pamm.tray_geometry import supported_positions, outline, outline_gap
        env = SimpleNamespace(objects={'bun': None, 'skewer': None, 'c_tray': None})
        skewer = _bar([-.15, -.15], [.15, .15], .02)
        relative = np.array([[-.05, -.03], [.05, -.03], [.05, .03], [-.05, .03]])
        with patch('pamm.tray_geometry.collision_points', return_value=skewer), \
             patch('pamm.tray_geometry.floor_supported', return_value=True):
            point = next(supported_positions(env, 'bun', relative, np.zeros(2), frame=self.FRAME), None)
        # Its bounding rectangle spans almost the whole tray; the bar itself does not.
        self.assertIsNotNone(point)
        self.assertGreaterEqual(outline_gap(outline(relative + point), outline(skewer)), .025 - 1e-9)

    def _status(self, points):
        from pamm.tray_geometry import tray_status
        env = SimpleNamespace(objects={'bun': 'bun', 'skewer': 'skewer', 'c_tray': 'c_tray'},
                              check_contact=lambda a, b: True)
        with patch('pamm.tray_geometry.tray_frame', return_value=self.FRAME), \
             patch('pamm.tray_geometry.collision_points', side_effect=lambda _, n: points[n.removesuffix('_main')]), \
             patch('pamm.tray_geometry.floor_supported', return_value=True):
            return tray_status(env, 'bun')

    def test_settled_neighbours_are_both_home_but_stacking_is_not(self):
        skewer = _bar([-.15, -.15], [.15, .15], .02)
        box = lambda x0, y0, x1, y1, z0=0.: np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z0 + .05)])
        beside = box(.02, -.12, .14, -.02)              # in the skewer's rectangle, 3 cm from the bar
        touching = box(.005, -.10, .12, -.005)          # resting against the bar
        on_top = box(-.06, -.06, .06, .06, z0=.02)      # lying across the bar
        self.assertTrue(self._status(dict(bun=beside, skewer=skewer))[0])
        self.assertTrue(self._status(dict(bun=touching, skewer=skewer))[0])
        ok, detail = self._status(dict(bun=on_top, skewer=skewer))
        self.assertFalse(ok)
        self.assertFalse(detail['clear'])
