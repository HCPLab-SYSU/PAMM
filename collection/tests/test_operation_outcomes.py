import unittest
from pamm.operation_outcomes import operation_outcome
from pamm.support_relations import segment_box


class OperationOutcomeTest(unittest.TestCase):
    def test_false_home_is_failure_without_exception(self):
        self.assertEqual(operation_outcome(dict(kind='place', pick_ok=True, inside=False)), 'failed')

    def test_missing_release_is_unknown_not_success(self):
        action = dict(kind='place', inside=True, pick_ok=True)
        self.assertEqual(operation_outcome(action), 'uncertain')
        action['placement_evidence'] = dict(home=dict(state='true'), released=True)
        self.assertEqual(operation_outcome(action), 'success')

    def test_unexecuted_is_not_failed_grasp(self):
        self.assertEqual(operation_outcome(dict(fail_mode='pick_route_unavailable'),
                         dict(t0=100, t1=100)), 'not_executed')

    def test_stage_requires_supported_release_and_actual_landing(self):
        action = dict(kind='stage', placement_evidence=dict(released=True, stable_support=True,
                                                           valid_landing=True))
        self.assertEqual(operation_outcome(action), 'success')
        action['placement_evidence']['valid_landing'] = False
        self.assertEqual(operation_outcome(action), 'failed')
        action['placement_evidence']['valid_landing'] = True
        action['placement_evidence']['stable_support'] = False
        self.assertEqual(operation_outcome(action), 'uncertain')

    def test_aborted_and_zero_frame_segments_keep_distinct_results(self):
        from pamm.operation_outcomes import annotate_segments
        segments = [dict(i=i, obj='o0', kind='place', t0=0, t1=end)
                    for i, end in enumerate((0, 20, 40))]
        actions = [dict(i=2, obj='o0', kind='place', inside=False)]
        annotate_segments(segments, actions)
        self.assertEqual([s['operation_outcome'] for s in segments],
                         ['not_executed', 'uncertain', 'failed'])

    def test_barrier_segment_does_not_confuse_support_below_with_wall(self):
        self.assertTrue(segment_box([0,0,1.03], [1,0,1.03], [[.4,-1,.9],[.5,1,2]]))
        self.assertFalse(segment_box([0,0,1.03], [1,0,1.03], [[-.1,-1,.8],[1.1,1,1.0]]))
