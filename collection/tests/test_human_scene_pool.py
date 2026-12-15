from copy import deepcopy
import pytest
from pamm.human_scene_pool import HumanScenePool, layout_key


def templates():
    config=dict(target='F', seeds=dict(env_seed=12,object_seed=42),
                episode=dict(episode_id='room',objects=[{'asset_variant':'precise'}]))
    return {p:dict(id=p,label=p,config={**deepcopy(config),'target':p}) for p in 'FCGS'}


def test_consumption_restart_and_new_shared_layout(tmp_path):
    path=tmp_path/'inventory.json';pool=HumanScenePool(path,templates(),budget=2)
    pool.reserve('F','session-f')
    restored=HumanScenePool(path,templates(),budget=2)
    assert 'F' not in restored.pending()
    with pytest.raises(ValueError):restored.reserve('F','duplicate')
    for p in 'FCGS':
        if p!='F':restored.reserve(p,'session-'+p.lower())
        restored.finish(p,session_id='session-'+p.lower(),success=True)
    rows=list(restored.pending().values())
    assert len(rows)==4 and len({layout_key(r['config']) for r in rows})==1
    assert all(r['config']['seeds']['object_seed']==43 for r in rows)
    assert all(r['config']['episode']['objects'][0]['asset_variant']=='precise' for r in rows)
    for r in rows:restored.finish(r['id'],outcome='validation_failed')
    assert not HumanScenePool(path,templates(),budget=2).pending()  # bound persists across restarts


def test_budget_increase_preserves_consumption_and_replenishes(tmp_path):
    path=tmp_path/'inventory.json'
    pool=HumanScenePool(path,templates(),budget=2)
    for preference in 'FCGS':
        pool.reserve(preference,'session-'+preference)
        pool.finish(preference,session_id='session-'+preference,success=True)
    before=deepcopy(pool.data['entries'])
    upgraded=HumanScenePool(path,templates(),budget=25)
    assert all(f['budget']==25 for f in upgraded.data['families'].values())
    assert all(upgraded.data['entries'][key]==row for key,row in before.items())
    assert {r['generation'] for r in upgraded.pending().values()}=={1}


def test_restart_reconciles_worker_closed_before_inventory_commit(tmp_path):
    import json
    pool=HumanScenePool(tmp_path/'pool.json',templates())
    pool.reserve('F','done');pool.reserve('C','unknown')
    history=tmp_path/'sessions';(history/'done').mkdir(parents=True)
    (history/'done'/'session.json').write_text(json.dumps(dict(status='closed')))
    export = history/'done'/'exports'/'sample'
    export.mkdir(parents=True)
    (export/'manifest.json').write_text(json.dumps(dict(success=True)))
    pool.reserve('G','abandoned')
    (history/'abandoned').mkdir()
    (history/'abandoned'/'session.json').write_text(json.dumps(dict(status='closed')))
    restored=HumanScenePool(tmp_path/'pool.json',templates(),history=history)
    assert 'G' in restored.pending()
    assert restored.data['entries']['F']['state']=='consumed'
    assert restored.data['entries']['C']['state']=='reserved'
    assert 'C' not in restored.pending()


def test_catalog_preserves_reservations(tmp_path):
    from pamm.human_room_catalog import SCHEMA, LAYOUT_V2
    pool=HumanScenePool(tmp_path/'pool.json',templates(),catalog_managed=True)
    assert not pool.pending()
    rows=[]
    for p in 'FCGS':
        cfg={**deepcopy(templates()[p]['config']),
             'expected_room_identity':'room-physical',
             'expected_initial_state_id':'exact-state'}
        rows.append(dict(id='new-'+p,label='new-'+p,room_identity='room-physical',
            split='train',generation=0,admission_revision='revision',config=cfg))
    catalog=dict(schema=SCHEMA,layout_schema=LAYOUT_V2,goals=dict(train=1,test=1),revision='revision',requests=rows)
    assert pool.import_catalog(catalog)
    assert set(pool.pending())=={'new-'+p for p in 'FCGS'}
    pool.reserve('new-F','one')
    assert not pool.import_catalog(catalog)
    assert pool.data['entries']['new-F']['state']=='reserved'


def test_catalog_rejects_relabelled_initial_state(tmp_path):
    from pamm.human_room_catalog import SCHEMA, LAYOUT_V2
    pool=HumanScenePool(tmp_path/'pool.json',templates(),catalog_managed=True)
    row=dict(id='x',label='x',room_identity='room',split='test',generation=0,
             admission_revision='v',config=dict(target='F',expected_room_identity='room',
                 expected_initial_state_id='state',seeds={},episode={}))
    catalog=dict(schema=SCHEMA,layout_schema=LAYOUT_V2,goals=dict(train=1,test=1),revision='v',requests=[row])
    pool.import_catalog(catalog)
    modified=deepcopy(catalog)
    modified['requests'][0]['config']['expected_initial_state_id']='different'
    with pytest.raises(ValueError,match='changed'):
        pool.import_catalog(modified)


def test_only_successful_sessions_consume_their_scene(tmp_path):
    pool=HumanScenePool(tmp_path/'inventory.json',templates(),budget=2)
    pool.reserve('F','s1')
    pool.finish('F',session_id='s1',outcome='closed',success=False)
    assert 'F' in pool.pending()
    assert pool.data['entries']['F']['attempts'][0]['session_id']=='s1'
    pool.reserve('F','s2')
    pool.finish('F',session_id='s2',outcome='closed',success=True)
    assert 'F' not in pool.pending() and pool.data['entries']['F']['state']=='consumed'


def test_rejecting_a_layout_retires_all_its_targets(tmp_path):
    pool=HumanScenePool(tmp_path/'inventory.json',templates(),budget=2)
    pool.reserve('F','s1')
    retired=pool.reject_layout('F',session_id='s1',reason='物品卡在墙里')
    assert sorted(retired)==sorted('FCGS')
    assert all(pool.data['entries'][p]['state']=='rejected' for p in 'FCGS')
    assert pool.data['entries']['C']['rejection_reason']=='物品卡在墙里'


def test_a_preheat_killed_by_a_signal_does_not_retire_its_scene(tmp_path):
    path=tmp_path/'inventory.json';pool=HumanScenePool(path,templates(),budget=2)
    pool.finish('F',outcome='Worker exited with code -15; saved evidence retained')    # machine shutdown
    pool.finish('C',outcome='Screened physical initial state could not be reproduced')
    assert pool.data['entries']['F']['state']==pool.data['entries']['C']['state']=='rejected'
    again=HumanScenePool(path,templates(),budget=2)                                      # next start
    assert again.data['entries']['F']['state']=='pending'
    assert again.data['entries']['F']['attempts'][-1]['outcome'].startswith('Worker exited with code -15')
    assert again.data['entries']['C']['state']=='rejected'                                # a real failure stays out


def test_a_failed_attempt_keeps_its_reason(tmp_path):
    pool=HumanScenePool(tmp_path/"inventory.json",templates(),budget=2)
    pool.reserve("F","s1")
    pool.finish("F",session_id="s1",outcome="failed",success=False,reason="AttributeError: x")
    assert pool.data["entries"]["F"]["attempts"][-1]["reason"]=="AttributeError: x"
