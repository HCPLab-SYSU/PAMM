from collections import Counter
import hashlib
from pamm.suite import load_suite, select_rows, suite_digest, suite_path

def test_resume_signatures_match_catalog_files():
    for name in ('agent40', 'seen161'):
        assert suite_digest(load_suite(name)) == hashlib.sha256(suite_path(name).read_bytes()).hexdigest()

def test_frozen_suites():
    seen, agent = map(select_rows, ('seen161','agent40'))
    counts = Counter(r['layout_id'] for r in seen)
    assert len(seen) == 644 and len(counts) == 161 and set(counts.values()) == {4}
    assert sum(r['training_demonstration'] for r in seen) == 491
    for layout in counts:
        assert {r['config']['target'] for r in seen if r['layout_id'] == layout} == set('FCGS')
    assert [r['case_index'] for r in agent] == list(range(40))
    first = {r['layout_id'] for r in agent[:20]}
    last = {r['layout_id'] for r in agent[20:]}
    assert len(first) == 5 and not first.intersection(counts)
    assert len(last) == 20 and last.issubset(counts)
    assert [r['group'] for r in agent] == ['original_test']*20 + ['mix_seen_selected']*20

