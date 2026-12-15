import hashlib
import json
import numpy as np
import pytest
from collection.scripts.score_interactive_export import source_identity


def test_source_binding_verifies_immutable_export(tmp_path):
    raw=tmp_path/'trajectory.npz'
    np.savez(raw,action=np.zeros((1,12),np.float32))
    digest=hashlib.sha256(raw.read_bytes()).hexdigest()
    metadata=dict(job_id='job',artifacts={'trajectory':dict(relative_path='trajectory.npz',sha256=digest)})
    (tmp_path/'manifest.json').write_text(json.dumps(metadata))
    _,path,binding=source_identity(tmp_path)
    assert path==raw and binding['trajectory_sha256']==digest
    assert binding['manifest_sha256']==hashlib.sha256((tmp_path/'manifest.json').read_bytes()).hexdigest()
    raw.write_bytes(raw.read_bytes()+b'corrupted')
    with pytest.raises(ValueError,match='checksum'):source_identity(tmp_path)


def test_cpu_environment_scopes_native_renderer_override(monkeypatch):
    import sys
    from types import SimpleNamespace
    import pamm.replay_state as replay
    from collection.scripts.score_interactive_export import cpu_environment
    calls=[]
    def original(**kwargs):
        calls.append(kwargs)
        return 'native'
    stub=SimpleNamespace(make=original)
    monkeypatch.setitem(sys.modules,'robosuite',stub)
    monkeypatch.setattr(replay,'recorded_environment',lambda metadata:stub.make(
        env_name='PreferenceTidy',has_offscreen_renderer=True,use_camera_obs=True))
    assert cpu_environment({})=='native'
    assert calls==[dict(env_name='PreferenceTidy',has_renderer=False,
        has_offscreen_renderer=False,use_camera_obs=False)]
    assert stub.make is original


def test_interactive_export_scores_the_same_trajectory_as_the_benchmark(tmp_path):
    from collection.scripts.score_interactive_export import score_export
    from pamm.evaluation_metrics import evaluate_export

    source = tmp_path / "job"
    source.mkdir()
    initial = dict(a=dict(pos=[0, 0, 1], home=False, support="counter", stable=True, released=True))
    meta = dict(job_id="job", initial_state_id="test", source="interactive_no_assist", grasp_assist=False,
                frames=1, success=False, request=dict(max_steps=10, target="G"),
                initial_component_states=initial, semantic_objects=dict(a=dict(asset="spray", group="cleaner", home="sink")))
    (source / "manifest.json").write_text(json.dumps(meta))
    np.savez(source / "trajectory.npz", preference_evidence_json=[json.dumps(dict(states=initial))],
             physical_events_json=["[]"], evaluation_contacts_json=['{"contacts": {}}'],
             execution_evidence_json=[json.dumps(dict(object_travel=dict(distance=.2, after=[0, .2])))])
    result = score_export(source, tmp_path / "offline.json")
    assert result["status"] == "completed"
    assert result["metrics"] == evaluate_export(source, tmp_path / "benchmark")
    assert result["metrics"]["paper"]["PS"] == 0.
