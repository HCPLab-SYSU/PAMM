import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from pamm.navigation_cost import approach_options, two_leg_cost


class FacingCostTest(unittest.TestCase):
    def test_verified_container_stand_preferred_only_with_matching_signature(self):
        from pamm.navigation_cost import destination_stands
        ctrl=SimpleNamespace(env=SimpleNamespace(),obj_pos=lambda _:np.zeros(3),
            spawn_stands={'c_tray_main':dict(stand=[.6,.2],pose_signature={'recorded':True})})
        sampler=SimpleNamespace(stands=lambda _: [np.array([.48,0.])])
        with patch('pamm.scene_placement.LayoutSampler',return_value=sampler), \
             patch('pamm.admitted_pose.valid_entry',return_value=True):
            np.testing.assert_array_equal(destination_stands(ctrl,[0.,0.,0.])[0],[.6,.2])
        with patch('pamm.scene_placement.LayoutSampler',return_value=sampler), \
             patch('pamm.admitted_pose.valid_entry',return_value=False):
            np.testing.assert_array_equal(destination_stands(ctrl,[0.,0.,0.])[0],[.48,0.])

    def test_estimator_consumes_execution_facing_candidates(self):
        pose = np.zeros(12)
        ctrl = SimpleNamespace()
        candidate = dict(planner='aligned', path=[[1., 2.]])
        with patch('pamm.collision_nav.facing_candidates', return_value=iter([candidate])) as shared:
            self.assertEqual(approach_options(ctrl, [1, 2], [2, 2], pose, 'o0_main'),
                             ('aligned', [[1., 2.]]))
        self.assertIs(shared.call_args.kwargs['qpos_override'], pose)
        self.assertEqual(shared.call_args.kwargs['held_body'], 'o0_main')

    def test_translatable_goal_with_blocked_facing_is_rejected(self):
        ctrl = SimpleNamespace(byaw=0, obj_pos=lambda body: np.zeros(3))
        planner = SimpleNamespace(qpos=np.zeros(12))
        with patch('pamm.navigation_cost.approach_options',
                   side_effect=[(planner, [[0., 0.]]), (None, None)]), \
             patch('pamm.navigation_cost.held_pose', return_value=(np.zeros(12), None)), \
             patch('pamm.navigation_cost.translation_options') as translation:
            result = two_leg_cost(ctrl, 'o0_main', [[0., 0.]], [[1., 0.]], home_facing=[2., 0.])
        self.assertIsNone(result['cost'])
        self.assertEqual(result['reason'], ['carry_route_unavailable'])
        translation.assert_not_called()


if __name__ == '__main__':
    unittest.main()
