import json
import pytest
from collection.scripts.make_g1d_inputs import inventory, screened
from pamm.human_room_catalog import LAYOUT_V2, SCHEMA


def catalog():
    def request(seed, t):
        return dict(id=f'L{seed}-{t}', room_identity='room', generation=seed, split='train', admission_revision='rev',
                    config=dict(episode={'objects':[]},seeds=dict(env_seed=7,object_seed=seed),target=t,
                                expected_room_identity='room',expected_initial_state_id=f'state{seed}'))
    return dict(schema=SCHEMA, layout_schema=LAYOUT_V2, goals=dict(train=1,test=0), revision='rev',
                requests=[request(s,t) for s in range(2) for t in 'FCGS'])


def test_passing_layout_retains_all_and_only_its_preference_rows():
    c=catalog(); assert len(inventory(c)['entries'])==2
    lines=[json.dumps(dict(layout=f'L7_{s}',suitable=not s)) for s in range(2)]
    out=screened(c,lines); assert [r['id'] for r in out['requests']]==[f'L0-{t}' for t in 'FCGS']
    for invalid in (lines[:1],lines+lines[:1],[lines[0],json.dumps(dict(layout='wrong',suitable=True))]):
        with pytest.raises(ValueError): screened(c,invalid)
