"""Test model restoration across colour and structural changes."""
from types import SimpleNamespace
import zlib

import mujoco
import pytest

from pamm import replay_state


def scene(rgba='0.1 0.2 0.3 0.5', size='0.25 0.3 0.015'):
    xml = ('<mujoco><worldbody><body name="counter">'
           f'<geom name="counter_top_0" type="box" size="{size}" rgba="{rgba}" group="0"/>'
           '<geom name="counter_visual" type="box" size="0.25 0.3 0.015" rgba="1 1 1 1" group="1"/>'
           '</body></worldbody></mujoco>')
    model = mujoco.MjModel.from_xml_string(xml)
    sim = SimpleNamespace(model=SimpleNamespace(_model=model))
    return SimpleNamespace(sim=sim, model=SimpleNamespace(get_xml=lambda: xml))


@pytest.fixture(autouse=True)
def fresh_cache():
    replay_state._MANIFESTS.clear()
    yield
    replay_state._MANIFESTS.clear()


def test_rebuild_differing_only_in_debug_colours_adopts_the_recorded_model():
    recorded = replay_state.model_manifest(scene('0.72 0.17 0.22 0.5'))
    rebuilt = scene('0.02 0.88 0.29 0.5')
    assert replay_state.model_manifest(rebuilt)['binary_sha256'] != recorded['binary_sha256']
    assert replay_state.adopt_recorded_colors(rebuilt, recorded)
    assert replay_state.model_manifest(rebuilt)['binary_sha256'] == recorded['binary_sha256']
    assert replay_state.model_source_xml(rebuilt) == recorded['xml']
    assert rebuilt._mm_admission_model_identity is None


def test_any_physical_difference_keeps_the_rebuilt_model_untouched():
    recorded = replay_state.model_manifest(scene('0.72 0.17 0.22 0.5', size='0.25 0.3 0.02'))
    rebuilt = scene('0.02 0.88 0.29 0.5')
    before = rebuilt.sim.model._model.geom_rgba.copy()
    assert not replay_state.adopt_recorded_colors(rebuilt, recorded)
    assert (rebuilt.sim.model._model.geom_rgba == before).all()
    assert not hasattr(rebuilt, '_mm_loaded_model_source')


def test_a_model_is_compressed_once_per_worker(monkeypatch):
    calls = []
    real = zlib.compress
    monkeypatch.setattr(replay_state.zlib, 'compress', lambda data, level=-1: calls.append(level) or real(data, level))
    env = scene()
    first, second = replay_state.model_manifest(env), replay_state.model_manifest(env)
    assert first == second and first is not second and calls == [1]
    binary = zlib.decompress(__import__('base64').b64decode(first['binary_zlib_base64']))
    assert __import__('hashlib').sha256(binary).hexdigest() == first['binary_sha256']
