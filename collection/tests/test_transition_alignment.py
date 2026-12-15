import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from pamm.trajectory_schema import episode_end, aligned_next_states, object_execution, failure_boundary


def one_placement(name):
    placed = set()
    return SimpleNamespace(specs={name: {}}, placed_attempts=placed, home=lambda n: False,
        next_action=lambda: ("place", name), decisions=[dict(decision_id="d0", routes={name: {}}, attempt=1)],
        report_execution=lambda *args: placed.add(name))


class TransitionAlignmentTest(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('PAMM_RUN_SIM_TESTS') == '1', 'requires collection runtime imports')
    def test_exhausted_recovery_stops_once_and_retains_failure_record(self):
        from pamm import scene_setup as collect
        ctrl = SimpleNamespace(_live_planner=one_placement('o1'), _sticky_body=None, _semantic_specs={}, _target_preference='G',
            obj_pos=lambda name: np.array([0., 0., 1.]), pick=lambda *a, **k: (True, .077))
        records = []
        with patch('pamm.pick_approach.selected_route', return_value={}), \
             patch('pamm.operation_outcomes.placement_evidence', return_value={'home': {'state':'false'}, 'released':False}), \
             patch.object(collect, 'home_fx', return_value=None), \
             patch('pamm.tray_geometry.group_capacity', return_value=(True, {})), \
             patch.object(collect, 'movable_place_target', return_value=None), \
             patch.object(collect, '_grasp_failure', return_value=(None, {})), \
             patch.object(collect, '_grip_contacts', return_value=0), \
             patch.object(collect, '_safe_putdown', return_value=False) as recover:
            with self.assertRaisesRegex(collect.CarryConflict, 'recovery_exhausted'):
                collect.execute_plan(SimpleNamespace(), ctrl, {'o1': 'tray'}, {},
                                     frame_now=lambda: 42, recs_out=records)
        self.assertEqual(recover.call_count, 1)
        self.assertEqual([r['kind'] for r in records], ['recovery', 'place'])
        self.assertEqual(records[0]['fail_mode'], 'recovery_failed')
        self.assertEqual(records[1]['fail_frame'], 42)

    @unittest.skipUnless(os.environ.get('PAMM_RUN_SIM_TESTS') == '1', 'requires collection runtime imports')
    def test_executor_captures_failure_before_recovery_motion(self):
        from pamm import scene_setup as collect
        frame = [5295]
        def pick(*args, **kwargs):
            frame[0] = 6368
            return True, .077
        def recover(*args, **kwargs):
            frame[0] = 7275
            return True
        ctrl = SimpleNamespace(_live_planner=one_placement('o1'), _sticky_body=None, _semantic_specs={}, _target_preference='G',
            obj_pos=lambda name: np.array([0., 0., 1.]), pick=pick)
        records, segments = [], []
        with patch('pamm.pick_approach.selected_route', return_value={}), \
             patch('pamm.operation_outcomes.placement_evidence', return_value={'home': {'state':'false'}, 'released':False}), \
             patch.object(collect, 'home_fx', return_value=None), \
             patch('pamm.tray_geometry.group_capacity', return_value=(True, {})), \
             patch.object(collect, 'movable_place_target', return_value=None), \
             patch.object(collect, '_grasp_failure', return_value=(None, {})), \
             patch.object(collect, '_grip_contacts', return_value=0), \
             patch.object(collect, '_safe_putdown', side_effect=recover):
            collect.execute_plan(SimpleNamespace(), ctrl, {'o1': 'tray'}, {},
                frame_now=lambda: frame[0], recs_out=records,
                on_action=lambda *args: segments.append((args[1], frame[0])))
        self.assertEqual(segments, [('place', 5295), ('recovery', 6368)])
        self.assertEqual(records[0]['trigger_frame'], 6368)
        self.assertEqual(records[1]['fail_frame'], 6368)
        self.assertEqual(records[1]['fail_frame_kind'], 'detected_failure_before_recovery')

    def test_recovery_does_not_move_failure_to_episode_end(self):
        # recording02 o1 REC began at 6368, but its action result was only
        # emitted at 7275. That later timestamp did not describe detection.
        self.assertEqual(failure_boundary('target_invalid', 7275, recovery_started_at=6368),
                         (6368, 'detected_failure_before_recovery'))
        self.assertEqual(failure_boundary('dropped', 7275, 6000, 6368), (6000, 'detected_drop'))
        self.assertEqual(failure_boundary('target_invalid', 7275, 7000, 6368),
                         (6368, 'detected_failure_before_recovery'))
        self.assertEqual(failure_boundary(None, 5295, 5250), (-1, 'unknown'))

    def test_zero_frame_skip_is_not_execution(self):
        info = dict(per_obj_inside=[False,False],
                    segments=[dict(obj="a", t0=0,t1=0),dict(obj="b",t0=0,t1=12)],
                    actions=[dict(obj="a",fail_mode="unreachable"),dict(obj="b",fail_mode="drop")])
        result = object_execution(["a","b"], info)
        self.assertEqual(result["a"]["status"], "not_executed")
        self.assertEqual(result["a"]["failure_modes"], ["unreachable"])
        self.assertEqual(result["b"]["status"], "failed")

    def test_navigation_frames_do_not_imply_a_grasp_attempt(self):
        info=dict(per_obj_inside=[False],
            segments=[dict(obj='a',i=0,t0=0,t1=501)],
            actions=[dict(obj='a',i=0,fail_mode='pick_approach_out_of_reach',
                          pick_evidence=dict(grasp_attempted=False,navigation_succeeded=True))])
        result=object_execution(['a'],info)['a']
        self.assertEqual(result['recorded_frames'],501)
        self.assertEqual(result['failure_events'][0]['phase'],'pregrasp')
        self.assertIs(result['failure_events'][0]['grasp_attempted'],False)

    def test_limits_and_exception_are_not_task_terminals(self):
        self.assertEqual(episode_end(False, "StepCap('step_cap_3')")["end_reason"], "step_limit")
        self.assertFalse(episode_end(False, "ValueError('bad')")["terminated"])
        self.assertTrue(episode_end(False, "CarryConflict('held')")["truncated"])
        self.assertTrue(episode_end(False)["terminated"])
        self.assertFalse(episode_end(True)["truncated"])

    def test_failure_events_do_not_invent_clean_prefixes(self):
        info=dict(per_obj_inside=[False],err='WallTimeLimit(3600)',
            segments=[dict(obj='a',i=2,segment_id=1,kind='place',t0=20,t1=90)],
            actions=[dict(obj='a',i=2,kind='place',pick_ok=True,fail_mode='place_still_held',
                          fail_frame=85,fail_frame_kind='detected_failure_boundary')])
        result=object_execution(['a'],info,[dict(selected='a')])['a']
        self.assertEqual(result['decision_indices'],[0])
        self.assertEqual(result['failure_events'][0]['phase'],'placement')
        self.assertEqual(result['failure_events'][0]['observed_frame'],85)
        self.assertEqual(result['failure_events'][1]['phase'],'interrupted')
        self.assertTrue(all(event['usable'] is None for event in result['failure_events']))

    def test_next_state_includes_last_transition(self):
        state = np.arange(60).reshape(3, 20)
        final = np.arange(20)+100
        result = aligned_next_states(state, final)
        np.testing.assert_array_equal(result[:-1], state[1:])
        np.testing.assert_array_equal(result[-1], final)
