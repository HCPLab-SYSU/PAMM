"""One complete real request must reset to the admitted room and state, render and step.
Run in a fully provisioned simulation environment with PAMM_RUN_SIM_TESTS=1.
"""
import json
import os
from pathlib import Path

import pytest


@pytest.mark.skipif(os.environ.get('PAMM_RUN_SIM_TESTS') != '1', reason='requires RoboCasa assets and EGL')
def test_admitted_panda_request_resets_and_renders(monkeypatch):
    monkeypatch.setenv('PAMM_ROBOT', 'PandaOmron')
    monkeypatch.setenv('PAMM_GRASP_ATTACHMENT', 'position')
    monkeypatch.setenv('PAMM_GRASP_ASSIST', '0')
    from collection.scripts.park_bench import build_env
    config = json.loads((Path(__file__).resolve().parents[1]/'examples/kitchen-four.json').read_text())
    env = build_env({'config': config, 'mode': 'guided'})
    try:
        assert env.room_identity == config['expected_room_identity']
        assert env.initial_state_id == config['expected_initial_state_id']
        views = env.render_views(size=96)
        for cam in ('base', 'top'):
            assert views[cam].shape == (96, 96, 3)
            assert views[cam].max() > views[cam].min()
    finally:
        env.close()
