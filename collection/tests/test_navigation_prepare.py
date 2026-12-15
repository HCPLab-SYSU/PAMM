"""Check execution and recording of navigation preparations."""
from contextlib import contextmanager
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from pamm.navigation_prepare import reset_for_navigation
from pamm.furniture_guard import FurnitureDisturbance
from pamm.job_progress import WallTimeLimit


class NavigationPrepareTest(unittest.TestCase):
    def run_case(self, obstacle, fatal=None):
        state={'preview':False,'back':False,'actual':[]}
        @contextmanager
        def preview(ctrl):
            prior=state.copy()
            state['preview']=True
            try:
                yield
            finally:
                state.update(prior)
        def retreat(**kwargs):
            self.assertEqual(kwargs['grip'],-1.)
            state['back']=True
            if not state['preview']:
                state['actual'].append('retreat')
        def reset():
            if fatal:
                raise fatal
            if obstacle and (obstacle=='always' or not state['back']):
                raise FurnitureDisturbance('cabinet')
            if not state['preview']:
                state['actual'].append('reset')
            return True
        ctrl=SimpleNamespace(env=SimpleNamespace(objects={},step=lambda _:None),
            gripper_holding_anything=lambda:False, _sticky_body=None,
            reset_arm=reset,retreat_from_fixture=retreat)
        with patch('pamm.navigation_prepare.preview_motion',preview), \
             patch('pamm.navigation_prepare.preparation_snapshot',return_value={'contacts':[]}), \
             patch('pamm.carry_clearance.robot_obstacle_penetration',return_value=0.):
            result=reset_for_navigation(ctrl)
        return result,state,ctrl

    def test_collision_uses_once_verified_open_reverse(self):
        ok,state,ctrl=self.run_case('direct')
        self.assertTrue(ok)
        self.assertEqual(state['actual'],['retreat','reset'])
        self.assertFalse(ctrl.last_navigation_preparation['previews'][0]['passed'])

    def test_no_safe_preparation_executes_nothing(self):
        ok,state,_=self.run_case('always')
        self.assertFalse(ok)
        self.assertEqual(state['actual'],[])

    def test_clear_reset_does_not_add_retreat(self):
        ok,state,_=self.run_case(None)
        self.assertTrue(ok)
        self.assertEqual(state['actual'],['reset'])

    def test_wall_limit_is_not_swallowed(self):
        with self.assertRaises(WallTimeLimit):
            self.run_case(None,WallTimeLimit('budget'))
