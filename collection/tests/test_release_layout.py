"""Check the bundled scene and collection entry points."""
import json
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def test_one_config_can_be_listed_without_starting_simulation():
    from collection.scripts.teleop_server import load_requests
    cfg = json.loads((ROOT/'examples/kitchen-four.json').read_text())
    rows = load_requests(ROOT/'examples/kitchen-four.json')
    assert [r['config'] for r in rows.values()] == [cfg]
    assert cfg['n_tidy'] == len(cfg['episode']['objects']) == 4
    assert cfg['target'] == 'F' and len(cfg['expected_initial_state_id']) == 64


def test_provenance_does_not_capture_unregistered_environment():
    from pamm.runtime import provenance
    with patch.dict('os.environ', {'DEMO_PRIVATE_NOTE': 'should-not-appear', 'PAMM_PRIVATE_NOTE': 'should-not-appear', 'PAMM_ROBOT':'PandaOmron'}):
        recorded = provenance()['environment']
    assert 'DEMO_PRIVATE_NOTE' not in recorded and 'PAMM_PRIVATE_NOTE' not in recorded
    assert recorded['PAMM_ROBOT'] == 'PandaOmron'
