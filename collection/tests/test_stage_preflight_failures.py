"""Known speculative failures reject candidates; real stop conditions propagate."""
from contextlib import contextmanager
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from pamm.carry_clearance import CarryClearanceError
from pamm.job_progress import WallTimeLimit
from pamm.stage_preflight import verify_stage, _verify_stage_motion


class StagePreviewFailures(unittest.TestCase):
    def test_diagnostics_survive_restoration_without_mutating_controller(self):
        from copy import deepcopy
        ctrl = SimpleNamespace(last_release={'released': None})
        before = deepcopy(vars(ctrl))
        @contextmanager
        def restoring(controller):
            try:
                yield
            finally:
                vars(controller).clear()
                vars(controller).update(deepcopy(before))
        def failed_motion(*args):
            ctrl.last_release = {'released': True}
            ctrl.last_navigation_preparation = dict(passed=False, previews=[
                dict(reason='robot_obstacle_collision', state=dict(contacts=['cabinet']))])
            return False, 'repick_preparation_failed'
        evidence = {}
        with patch('pamm.stage_preflight.preview_motion', restoring), \
             patch('pamm.stage_preflight._verify_stage_motion', failed_motion):
            result = verify_stage(ctrl, 'o0_main', np.zeros(3), np.zeros(2),
                                  None, None, None, diagnostics=evidence)
        self.assertEqual(result, (False, 'repick_preparation_failed'))
        self.assertEqual(vars(ctrl), before)
        self.assertTrue(evidence['release']['released'])
        self.assertEqual(evidence['preparation']['previews'][0]['reason'],
                         'robot_obstacle_collision')

    def test_blocked_release_handoff_never_starts_repick(self):
        from unittest.mock import Mock
        ctrl=SimpleNamespace(env=SimpleNamespace(fixtures={'counter':object()}),
            pick=Mock(return_value=(True,.1)),obj_pos=lambda _:np.array([0.,0.,1.]),
            last_release={'released':True})
        with patch('pamm.stage_preflight.place_on_counter',return_value=None), \
             patch('pamm.stage_preflight.bind_released_pick_stand'), \
             patch('pamm.navigation_prepare.reset_for_navigation',return_value=False):
            self.assertEqual(_verify_stage_motion(ctrl,'o0_main',np.array([0.,0.,1.]),
                np.zeros(2),None,lambda _:'counter',np.zeros(3),None),
                (False,'repick_preparation_failed'))
        ctrl.pick.assert_called_once()

    def test_home_leg_uses_live_shared_destination_after_retreat(self):
        events=[]
        fixture=object()
        ctrl=SimpleNamespace(env=SimpleNamespace(fixtures={'counter':object()}),
            pick=lambda *a,**k:(True,.1),obj_pos=lambda _:np.array([0.,0.,1.]),
            last_release={'released':True},
            retreat_from_fixture=lambda:events.append('retreat'),
            nav_to_xy=lambda stand,**kw:(events.append(('nav',tuple(stand))) or True,1.))
        def destination(*args):
            self.assertEqual(events,['retreat'])
            self.assertIs(args[2],fixture)
            return np.array([2.,0.])
        with patch('pamm.stage_preflight.place_on_counter',return_value=None), \
             patch('pamm.stage_preflight.bind_released_pick_stand'), \
             patch('pamm.navigation_prepare.reset_for_navigation',return_value=True), \
             patch('pamm.navigation_cost.choose_destination_stand',side_effect=destination):
            self.assertEqual(_verify_stage_motion(ctrl,'o0_main',np.array([0.,0.,1.]),
                np.zeros(2),None,lambda _:'counter',np.array([3.,0.,1.]),fixture),
                (True,'released_repicked_home_route_verified'))
        self.assertEqual(events,['retreat',('nav',(2.,0.))])

    def run_preview(self, error, on_repick):
        state = [0]
        calls = [0]
        @contextmanager
        def restoring(_):
            before = state[0]
            try:
                yield
            finally:
                state[0] = before
        def pick(*args, **kwargs):
            calls[0] += 1
            state[0] += 1
            if calls[0] == (2 if on_repick else 1):
                raise error
            return True, .1
        ctrl = SimpleNamespace(env=SimpleNamespace(fixtures={'counter': object()}),
            pick=pick, obj_pos=lambda _: np.array([0., 0., 1.]),
            place=lambda *a, **k: None, last_release={'released': True})
        with patch('pamm.stage_preflight.preview_motion', restoring), \
             patch('pamm.stage_preflight.place_on_counter',return_value=None), \
             patch('pamm.navigation_prepare.reset_for_navigation',return_value=True), \
             patch('pamm.stage_preflight.bind_released_pick_stand'):
            try:
                return verify_stage(ctrl, 'o0_main', np.array([0., 0., 1.]),
                    np.zeros(2), None, lambda _: 'counter', np.zeros(3))
            finally:
                self.assertEqual(state[0], 0)

    def test_source_and_repick_clearance_reject_after_restore(self):
        for repick in (False, True):
            with self.subTest(repick=repick):
                result = self.run_preview(CarryClearanceError('carry_clearance_unavailable'), repick)
                self.assertFalse(result[0])
                self.assertIn('carry_clearance_unavailable', result[1])

    def test_time_limit_and_unknown_errors_are_not_candidate_rejections(self):
        for error in (WallTimeLimit('budget'), RuntimeError('unexpected')):
            with self.subTest(error=type(error).__name__):
                with self.assertRaises(type(error)):
                    self.run_preview(error, True)


if __name__ == '__main__':
    unittest.main()
