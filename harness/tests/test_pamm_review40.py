import json

import pytest

from pamm_harness.settings import load
from scripts.launch_review40 import smoke_gate


def test_review40_preserves_pi05_protocol_and_enables_review():
    base = load('configs/experiments/pamm_harness40.yaml').run_config()
    review = load('configs/experiments/pamm_pi05_review40.yaml').run_config()
    assert review.action_review['enabled']
    assert review.action_review['api_key_env'] == 'PAMM_REVIEW_API_KEY'
    assert review.output_root != base.output_root
    assert (review.model, review.effort) == (base.model, base.effort)
    for key in ('checkpoint', 'policy_config', 'catalogs', 'catalog_selection', 'seed', 'chunk',
                'metrics', 'spl', 'ne', 'export', 'spl_cache'):
        assert review.pamm[key] == base.pamm[key]


def test_smoke_gate_requires_real_review_success(tmp_path):
    (tmp_path/'artifact_audit.json').write_text(json.dumps({'status': 'passed', 'completed': 1}))
    episode = tmp_path/'20_harness'
    episode.mkdir()
    report = {'policy_calls': 12, 'action_review_enabled': True, 'action_review_calls': 12,
              'action_review_adjustments': 2, 'action_review_fallbacks': 0, 'action_review_seconds': 30.}
    for change, message in [({'action_review_fallbacks': 1}, 'Action review failed'),
                            ({'action_review_calls': 0}, 'every'),
                            ({'action_review_calls': 11}, 'every'),
                            ({'action_review_enabled': False}, 'every')]:
        (episode/'report.json').write_text(json.dumps({**report, **change}))
        with pytest.raises(RuntimeError, match=message):
            smoke_gate(tmp_path)
    (episode/'report.json').write_text(json.dumps(report))
    assert smoke_gate(tmp_path)['adjustments'] == 2
