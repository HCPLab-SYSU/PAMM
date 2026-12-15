"""LeRobot v3 export and Franka training readback."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from collection.scripts import export_lerobot as writer


def session(root, i):
    job = root / str(i) / "exports" / str(i)
    job.mkdir(parents=True)
    (job.parent.parent / "session.json").write_text(json.dumps(dict(request_id="human-v2-4obj-r1111-FxG-G")))
    meta = dict(job_id=str(i), frames=24, success=True, info=dict(lang_goal="tidy up"),
                request=dict(target="G", n_tidy=4, episode=dict(conflict_cell="FxG")),
                human_source=dict(human_operators=["Test Operator"]))
    (job / "manifest.json").write_text(json.dumps(meta))
    flags = {k: np.zeros(24, bool) for k in writer.FLAGS}
    flags["flag_idle"][10:23] = True
    flags["problem"][-1] = True
    np.savez(job / "trajectory.npz", state=np.arange(24*20).reshape(24, 20),
             action=np.arange(24*12).reshape(24, 12), control_source=np.full(24, "human"), **flags)
    return job


def render(args, job, texture, path):
    with path.open("wb") as stream:
        stream.write((json.dumps(dict(frames=24, rows=25, size=224, texture=None)) + "\n").encode())
        for t in range(25):
            for base in (20, 120):
                stream.write(np.full((224, 224, 3), base + t*3 + int(job.name)*10, np.uint8).tobytes())
    return path


def test_frame_count_and_robot_profiles(tmp_path):
    assert writer.features()["state"]["shape"] == (20,)
    assert writer.features()["actions"]["shape"] == (12,)
    assert writer.features("G1DDex1")["command_prev"]["shape"] == (38,)
    path = tmp_path / "incomplete"
    path.write_bytes(b"rgb")
    with path.open("rb") as stream, pytest.raises(RuntimeError, match="stopped early"):
        list(writer.read_frames(stream, 1))


def test_export_resume_and_train(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "cache"))
    native = pytest.importorskip("lerobot.datasets.lerobot_dataset")
    training = Path(__file__).resolve().parents[2] / "training"
    monkeypatch.syspath_prepend(str(training))
    monkeypatch.syspath_prepend(str(training / "simulation" / "tools"))
    monkeypatch.setenv("PI05_RUN_ROOT", str(tmp_path / "run"))
    monkeypatch.setenv("PI05_DATA_ROOT", str(tmp_path / "data"))
    from public_data import prepare, PublicWindows
    from prepare import prepare as prepare_training
    from pamm_bc import create_dataset

    for i in range(3):
        session(tmp_path / "sessions", i)
    monkeypatch.setattr(writer, "render_to_file", render)
    cmd = ["export", "--roots", str(tmp_path / "sessions"), "--out", str(tmp_path / "datasets"),
           "--target", "G", "--render-python", sys.executable, "--limit", "2"]
    monkeypatch.setattr(sys, "argv", cmd)
    writer.main()
    source = tmp_path / "datasets" / "greedy"
    assert json.loads((source / "meta/info.json").read_text())["total_episodes"] == 2
    monkeypatch.setattr(sys, "argv", cmd + ["--resume"])
    writer.main()
    writer.main()
    info = json.loads((source / "meta/info.json").read_text())
    assert (info["codebase_version"], info["robot_type"], info["fps"]) == ("v3.0", "panda_omron", 20)
    assert (info["total_frames"], info["total_episodes"]) == (63, 3)
    for key in ("image", "wrist_image"):
        assert info["features"][key]["shape"] == [224, 224, 3]
        assert info["features"][key]["info"]["video.codec"] == "av1"
    for key in ("control_source", "train_mask", *writer.FLAGS):
        assert info["features"][key]["shape"] == [1]
    text = (source / writer.ANNOTATIONS).read_text()
    assert "Test Operator" not in text and str(tmp_path) not in text
    records = [json.loads(line) for line in text.splitlines()]
    assert [r["episode_index"] for r in records] == [0, 1, 2]
    assert all(r["cleaning"]["kept"] == 21 and r["cleaning"]["masked"] == 1 for r in records)
    data = native.LeRobotDataset("pamm/greedy", root=source, video_backend="pyav")
    assert len(data) == 63 and tuple(data[42]["image"].shape) == (3, 224, 224)

    repo = "pamm/franka_tidy_G"
    dest = tmp_path / "data" / repo
    prepare(source, dest, "franka", "G", None)
    with pytest.raises(ValueError, match="Masked"):
        PublicWindows(dest, 10)[11]
    prepare_training("G")
    windows = create_dataset(SimpleNamespace(repo_id=repo), 10)
    assert len(windows) == 33
    for i in (0, 10, 11, 22, 32):
        sample = windows[i]
        for key, base in (("image", 20), ("wrist_image", 120)):
            assert abs(sample[key].mean() - (base + i%11*3 + i//11*10)) < 5
        assert sample["state"][0] == i%11*20
        assert sample["actions"].shape == (10, 12) and sample["actions"][0, 0] == i%11*12


def test_g1d_simulation_export(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "cache"))
    native = pytest.importorskip("lerobot.datasets.lerobot_dataset")
    job = session(tmp_path / "sessions", 0)
    manifest = json.loads((job / "manifest.json").read_text())
    manifest.update(robot="G1DDex1", control_hz=30)
    (job / "manifest.json").write_text(json.dumps(manifest))
    with np.load(job / "trajectory.npz") as data:
        fields = dict(data)
    fields.update(state=np.zeros((24, 38)), action=np.ones((24, 13)), command_prev=np.full((24, 38), 2.))
    np.savez(job / "trajectory.npz", **fields)
    monkeypatch.setattr(writer, "render_to_file", render)
    monkeypatch.setattr(sys, "argv", ["export", "--robot", "G1DDex1", "--target", "G",
        "--roots", str(tmp_path / "sessions"), "--out", str(tmp_path / "export"), "--render-python", sys.executable])
    writer.main()
    source = tmp_path / "export" / "greedy"
    info = json.loads((source / "meta/info.json").read_text())
    assert info["robot_type"] == "g1d_dex1" and info["fps"] == 30
    data = native.LeRobotDataset("pamm/greedy", root=source, video_backend="pyav")
    row = data[3]
    assert tuple(row["state"].shape) == (38,) and tuple(row["actions"].shape) == (13,)
    assert tuple(row["command_prev"].shape) == (38,) and (row["command_prev"] == 2).all()
