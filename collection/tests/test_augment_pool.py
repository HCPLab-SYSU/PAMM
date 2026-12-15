import json
from types import SimpleNamespace

import collection.scripts.augment_runner as A


def session(tmp_path, sid):
    d = tmp_path / sid
    d.mkdir()
    (d / 'session.json').write_text(json.dumps(dict(id=sid, request_id='human-v2-4obj-r1-FxC-C', config=dict(seeds={}))))
    return str(d)


def test_slots_add_entries_with_their_own_seeds_and_the_cap_stops_at_four(tmp_path, monkeypatch):
    sources = tmp_path / 'sources.json'
    sources.write_text(json.dumps([dict(session=session(tmp_path, 'a' * 32), slots=5, round=2, cap=4, prior_success=3)]))
    pool = tmp_path / 'pool.json'
    A.build(SimpleNamespace(sources=str(sources), pool=str(pool), kinds='objects,robot,both'))
    entries = json.loads(pool.read_text())['entries']
    assert len(entries) == 5 and all('-r2-' in k for k in entries)
    seeds = [json.dumps(e['config']['seeds'], sort_keys=True) for e in entries.values()]
    assert len(set(seeds)) == 5                                     # every entry is a new scene
    A.build(SimpleNamespace(sources=str(sources), pool=str(pool), kinds='objects,robot,both'))
    assert len(json.loads(pool.read_text())['entries']) == 5        # building again adds nothing
    ran = []
    monkeypatch.setattr(A, 'run_entry', lambda entry, *a, **k: ran.append(entry['id']) or dict(state='success'))
    monkeypatch.setattr(A, 'available_gib', lambda: 1e9)
    A.run(SimpleNamespace(pool=str(pool), out=str(tmp_path), min_free_gib=0, max=None, video=False, keep_failed=False))
    states = [e['state'] for e in json.loads(pool.read_text())['entries'].values()]
    assert len(ran) == 1 and states.count('success') == 1 and states.count('capped') == 4   # 3 earlier + 1 = 4
