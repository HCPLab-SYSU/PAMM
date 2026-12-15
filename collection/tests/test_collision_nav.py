import unittest
import numpy as np
from types import SimpleNamespace
from unittest.mock import patch
from pamm.collision_nav import astar, retreat_limit, forward_limit, TranslationPlanner


class CollisionPathTest(unittest.TestCase):
    def test_station_sampler_and_routes_reject_guard_triggering_contact(self):
        from pamm.furniture_guard import planning_contact_rejected, disturbance
        for depth in (.00049, .0005, .00056, .003):
            runtime = disturbance(3, 0., depth, True)
            self.assertEqual(planning_contact_rejected(-depth, True, .003), runtime)
            self.assertEqual(planning_contact_rejected(-depth, True), runtime)
        self.assertFalse(planning_contact_rejected(-.0025, False, .003))
        self.assertTrue(planning_contact_rejected(-.0025, False))

    def test_drawer_contact_rejected_before_runtime_furniture_guard(self):
        planner=TranslationPlanner.__new__(TranslationPlanner)
        planner.robot={0}
        planner.movable_furniture={1:0}
        planner.model=SimpleNamespace(geom_id2name=lambda gid:('mobilebase0_g0_col','drawer_door')[gid])
        contact=SimpleNamespace(geom1=0,geom2=1,dist=-.0007633277478324409)
        planner.fk=SimpleNamespace(contact=[contact],ncon=1)
        self.assertFalse(planner.contacts_clear())
        self.assertEqual(planner.last_collision['pair'],['mobilebase0_g0_col','drawer_door'])
        contact.dist=.00001
        self.assertTrue(planner.contacts_clear())
        planner.movable_furniture={}
        contact.dist=-.0007633277478324409
        self.assertTrue(planner.contacts_clear())

    def test_creep_keeps_braking_room_before_near_cabinet(self):
        ctrl = SimpleNamespace(obj_pos=lambda _: np.zeros(3), _base_R=lambda: np.eye(3))
        planner = SimpleNamespace(exact_clear=lambda _: True,
            segment=lambda start,end,exact: exact and 0. <= end[0] < .06)
        with patch('pamm.collision_nav.TranslationPlanner', return_value=planner):
            self.assertEqual(forward_limit(ctrl,.16),0.)
        planner.segment = lambda start,end,exact: exact and 0. <= end[0] < .30
        with patch('pamm.collision_nav.TranslationPlanner', return_value=planner):
            self.assertAlmostEqual(forward_limit(ctrl,.16),.16)

    def test_retreat_respects_swept_obstacle_and_stopping_margin(self):
        ctrl = SimpleNamespace(obj_pos=lambda _: np.zeros(3), _base_R=lambda: np.eye(3))
        # A 20cm command overshoots a wall at 19cm; the bounded alternative
        # must leave braking space rather than accepting a clear endpoint.
        planner = SimpleNamespace(exact_clear=lambda _: True,
            segment=lambda start,end,exact: exact and -end[0] < .19)
        with patch('pamm.collision_nav.TranslationPlanner', return_value=planner):
            self.assertAlmostEqual(retreat_limit(ctrl,.20),.15)
        # An intervening obstacle blocks the long segment even if its endpoint
        # lies beyond it. Only the short segment before the obstacle is safe.
        planner.segment = lambda start,end,exact: exact and -end[0] < .075
        with patch('pamm.collision_nav.TranslationPlanner', return_value=planner):
            self.assertAlmostEqual(retreat_limit(ctrl,.20),.05)
        planner.exact_clear = lambda _: False
        with patch('pamm.collision_nav.TranslationPlanner', return_value=planner):
            self.assertEqual(retreat_limit(ctrl,.20),0.)

    def test_soft_risk_detours_but_never_blocks_only_route(self):
        grid = np.zeros((7, 9), bool)
        penalty = np.zeros_like(grid, dtype=float)
        penalty[2:5, 3:6] = 4
        path = astar(grid, (0, 3), (8, 3), penalty)
        self.assertTrue(any(y not in (2, 3, 4) for x, y in path))
        grid[:3, :] = True
        grid[4:, :] = True
        path = astar(grid, (0, 3), (8, 3), penalty)
        self.assertIsNotNone(path)
        self.assertTrue(all(y == 3 for x, y in path))

    def test_no_diagonal_passage_between_touching_obstacles(self):
        grid = np.array([[False, True], [True, False]])
        self.assertIsNone(astar(grid, (0, 0), (1, 1)))

    def test_wall_requires_detour_through_opening(self):
        grid = np.zeros((7, 7), bool)
        grid[:6, 3] = True
        path = astar(grid, (1, 1), (5, 1))
        self.assertIsNotNone(path)
        self.assertIn((3, 6), path)
        self.assertFalse(any(grid[y, x] for x, y in path))

    def test_sealed_wall_has_no_direct_drive_fallback(self):
        grid = np.zeros((7, 7), bool)
        grid[:, 3] = True
        self.assertIsNone(astar(grid, (1, 1), (5, 1)))


if __name__ == "__main__":
    unittest.main()
