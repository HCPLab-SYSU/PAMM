import json
from types import SimpleNamespace
import pytest
from pamm_harness.planner.pamm_runner import scene_rows

def test_catalog_all_preserves_order_and_training_split(tmp_path):
    rows=[{'id':f'case-{i}', 'split':'test' if i<20 else 'train', 'config':{'target':'FCGS'[i % 4], 'expected_initial_state_id':str(i)}} for i in range(40)]
    catalog=tmp_path/'catalog.json';catalog.write_text(json.dumps({'requests':rows}))
    cfg=SimpleNamespace(pamm={'eval_root':str(tmp_path),'catalogs':[str(catalog)],'catalog_selection':'all'})
    assert scene_rows(cfg)==rows
    rows.append(rows[0]);catalog.write_text(json.dumps({'requests':rows}))
    with pytest.raises(ValueError,match='Duplicate'):scene_rows(cfg)


def test_catalog_rejects_noncanonical_request_id(tmp_path):
    row = {'id': 'human-v2-4obj-r9311022-FxE-E', 'config': {'target': 'G'}}
    catalog = tmp_path / 'catalog.json'
    catalog.write_text(json.dumps({'requests': [row]}))
    cfg = SimpleNamespace(pamm={'eval_root': str(tmp_path), 'catalogs': [str(catalog)], 'catalog_selection': 'all'})
    with pytest.raises(ValueError):
        scene_rows(cfg)


def test_formal_config_loads():
    from pamm_harness.settings import load
    cfg=load('configs/experiments/pamm_harness40.yaml').run_config()
    assert cfg.pamm['spl'] and cfg.pamm['ne'] and cfg.pamm['export']
    assert cfg.pamm['catalog_selection']=='all'
    assert not cfg.action_review['enabled']
