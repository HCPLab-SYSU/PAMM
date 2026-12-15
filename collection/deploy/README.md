# Shared simulator

Run these commands from `collection/` on a Linux host with Python 3.11, an NVIDIA driver and EGL. The setup scripts pin RoboCasa and robosuite and apply the Panda gripper calibration used by collection and evaluation.

```bash
bash deploy/prepare_sim.sh "$PWD/.deps"
bash deploy/install_sim.sh "$PWD/.deps" "$PWD/.venv"
source .venv/bin/activate
python -m robocasa.scripts.download_kitchen_assets --type fixtures_lw objs_lw tex tex_generative
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
python deploy/check_sim.py --assets --render
```

The installation check verifies the simulator commits and gripper checksum, resolves the example kitchen assets and renders an RGB frame. Upstream assets use the terms of their respective distributors. [Third-party notices](../THIRD_PARTY_NOTICES.md)

Use the same environment for the [collection example](../README.md) and [PAMM Benchmark](../../benchmark/README.md). The [LeRobot exporter](../docs/export.md) and [policies](../../training/README.md) have separate Python environments. For the optional simulated G1D embodiment, see the [layout and asset guide](../docs/g1d_dataset_notes.md).
