"""A rejected released-arm route may use one safe preparation, never loop."""
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import numpy as np
from pamm.pick_approach import approach, geometric_grasp_stands


class PickPreparationTest(unittest.TestCase):
    def test_collision_free_far_stands_are_not_pick_candidates(self):
        sampler=SimpleNamespace(stands=lambda _: [np.array([r,0.]) for r in (.48,.63,.68,.73,.78)])
        chosen=geometric_grasp_stands(sampler,np.array([0.,0.,1.]))
        self.assertEqual([float(s[0]) for s in chosen],[.48,.63])

    def test_old_far_selected_stand_is_rejected_before_moving_or_resetting(self):
        ctrl=self.ctrl()
        ctrl.spawn_stands['o0_main']['stand']=[.72,0.]
        with patch('pamm.pick_approach.valid_entry',return_value=True), \
             patch('pamm.navigation_cost.approach_options') as search, \
             patch('pamm.navigation_prepare.reset_for_navigation') as prepare:
            self.assertFalse(approach(ctrl,'o0_main'))
        search.assert_not_called();prepare.assert_not_called()
        self.assertEqual(ctrl.last_pick_result['reason'],'pick_stand_out_of_reach')
        self.assertFalse(ctrl.last_pick_result['grasp_attempted'])

    def ctrl(self):
        return SimpleNamespace(_planned_pick_route=None,spawn_stands={'o0_main':{'stand':[1.,0.]}},
            obj_pos=lambda _:np.array([1.5,0.,1.]),last_pick_result={})

    def test_prepare_before_rejecting_extended_empty_arm(self):
        ctrl=self.ctrl()
        events=[]
        ctrl.nav_to_xy=lambda *a,**k:(events.append('navigate') or True,1.)
        def options(*a,**k):
            events.append('check')
            return None, [np.ones(2)] if 'prepare' in events else None
        def prepare(_):
            events.append('prepare')
            return True
        with patch('pamm.pick_approach.valid_entry',return_value=True), \
             patch('pamm.navigation_cost.approach_options',side_effect=options), \
             patch('pamm.navigation_prepare.reset_for_navigation',side_effect=prepare):
            self.assertTrue(approach(ctrl,'o0_main'))
        self.assertEqual(events,['check','prepare','check','navigate'])

    def test_safe_route_keeps_existing_preparation_order(self):
        ctrl=self.ctrl()
        ctrl.nav_to_xy=lambda *a,**k:(True,0.)
        with patch('pamm.pick_approach.valid_entry',return_value=True), \
             patch('pamm.navigation_cost.approach_options',return_value=(None,[])), \
             patch('pamm.navigation_prepare.reset_for_navigation') as prepare:
            self.assertTrue(approach(ctrl,'o0_main'))
        prepare.assert_not_called()

    def test_unsafe_preparation_never_navigates(self):
        ctrl=self.ctrl()
        with patch('pamm.pick_approach.valid_entry',return_value=True), \
             patch('pamm.navigation_cost.approach_options',return_value=(None,None)), \
             patch('pamm.navigation_prepare.reset_for_navigation',return_value=False) as prepare:
            self.assertFalse(approach(ctrl,'o0_main'))
        prepare.assert_called_once()
        self.assertEqual(ctrl.last_pick_result['reason'],'pick_preparation_unavailable')

    def test_permanent_obstacle_has_only_one_retry(self):
        ctrl=self.ctrl()
        with patch('pamm.pick_approach.valid_entry',return_value=True), \
             patch('pamm.navigation_cost.approach_options',return_value=(None,None)) as search, \
             patch('pamm.navigation_prepare.reset_for_navigation',return_value=True) as prepare:
            self.assertFalse(approach(ctrl,'o0_main'))
        self.assertEqual(search.call_count,2)
        prepare.assert_called_once()


if __name__=='__main__':
    unittest.main()
