from copy import deepcopy
import unittest
from pamm.smoke_batch import freeze_requests, reviewed_result


class SmokeBatchTest(unittest.TestCase):
    def test_frozen_host_allocations_are_disjoint_and_cannot_be_partially_bound(self):
        from pamm.smoke_batch import requests_for_worker
        rows=[dict(index=i,worker_machine='A' if i%2 else 'B') for i in range(5)]
        a=requests_for_worker(rows,'A');b=requests_for_worker(rows,'B')
        self.assertEqual(len(a)+len(b),5)
        self.assertFalse({r['index'] for r in a} & {r['index'] for r in b})
        with self.assertRaises(ValueError):
            requests_for_worker(rows,'C')
        with self.assertRaises(ValueError):
            requests_for_worker(rows+[dict(index=5)],'A')

    def setUp(self):
        self.provenance = dict(commit='frozen', files_sha256={'a.py': 'hash'}, environment={})
        from test_smoke_quartets import requests
        self.requests = requests()

    def test_exact_quartets_and_coverage(self):
        frozen = freeze_requests(self.requests, self.provenance)
        self.assertEqual(freeze_requests(frozen, self.provenance), frozen)
        for count in (4, 6):
            with self.assertRaises(ValueError):
                freeze_requests((self.requests*2)[:count], self.provenance)
        duplicate = deepcopy(self.requests)
        duplicate[-1] = duplicate[0]
        with self.assertRaises(ValueError):
            freeze_requests(duplicate, self.provenance)
        changed = dict(self.provenance, commit='different')
        with self.assertRaises(ValueError):
            freeze_requests(frozen, changed)
        for room in (None, 'one-room'):
            invalid = [dict(r, room_identity=room) for r in self.requests]
            with self.assertRaises(ValueError):
                freeze_requests(invalid, self.provenance)
        for key, value in [('target', 'G'), ('require_stage_repick', False), ('n_tidy', 5)]:
            invalid = deepcopy(self.requests)
            invalid[1][key] = value
            with self.assertRaises(ValueError):
                freeze_requests(invalid, self.provenance)

    def test_target_is_not_posterior_and_partial_never_passes(self):
        request = self.requests[0]
        result = dict(status='completed', success=True, normal_behavior=True, initial_state_id=request['expected_initial_state_id'],
            posterior=None, ambiguous=True, info=dict(per_obj_inside=[True]*4, actions=[
                dict(kind='stage', obj='o0', pick_ok=True, skipped=False),
                dict(kind='place_from_stage', obj='o0', inside=True, skipped=False)]))
        self.assertFalse(reviewed_result(request, result)['passed'])
        result.update(posterior='F', ambiguous=False)
        self.assertFalse(reviewed_result(request, result)['passed'])
        result.update(posterior_reviewed=True, calibration_sha256='human-calibration', quality_reviewer='reviewer')
        self.assertTrue(reviewed_result(request, result)['passed'])
        for change in (dict(success=False), dict(normal_behavior=False), dict(posterior='C')):
            self.assertFalse(reviewed_result(request, dict(result, **change))['passed'])
        result['info']['actions'][0]['skipped'] = True
        self.assertEqual(reviewed_result(request, result)['reason'], 'stage_repick_missing')
        result['info']['per_obj_inside'][0] = False
        self.assertEqual(reviewed_result(request, result)['reason'], 'not_four_of_four')


if __name__ == '__main__':
    unittest.main()
