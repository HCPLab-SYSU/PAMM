# PAMM: preference-aligned demonstration collection

This module implements the simulation data-collection pipeline for *How Should Robots Act? Evaluating Preference-Aligned Mobile Manipulation*. A mobile manipulator tidies a RoboCasa kitchen under a Functional (`F`), Categorical (`C`), Greedy (`G`) or Safety (`S`) preference. All four share the same object destinations. The preference determines the order of operations and intermediate placements.

The pipeline screens layouts, runs the autopilot, saves sessions for operator takeover, re-executes successful tasks under pose perturbations, and exports LeRobot v3.0 demonstrations. The default robot is a Franka Panda on an Omron base. The [optional G1-D adapter](docs/g1d_dataset_notes.md) requires G1-D assets and a separate layout screen.

## Start here

1. **Install the shared simulator** in a fresh environment using [the deployment guide](deploy/README.md). The setup registers the PAMM task and applies the gripper calibration. For evaluation, finish with the simulator verification step.
2. **Check one kitchen.** From the collection directory, in the simulator environment with assets installed:

   ```bash
   export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
   mkdir -p runs
   python -m scripts.fresh_bench --config examples/kitchen-four.json \
       --work runs/first-kitchen --max-steps 24 --video --frames-every 8
   ```

   Check `runs/first-kitchen/result.json`. A result with `steps: 24` and `outcome: "step_limit"` means the smoke test reached its step budget. Scene failures are recorded in the `error` field. The Franka loader checks the example’s room and initial-state IDs on reset.
3. **Collect your first demonstration.** Follow [the collection guide](docs/collection.md) to screen layouts, launch the local web UI, take over a scene, and return control to the autopilot. The [operator CLI](docs/AGENT_GUIDE.md) connects to the same service.
4. **Augment and export.** [The export guide](docs/export.md) covers perturbations, the cleaning criteria, direct LeRobot v3 export with AV1 video, and training preparation.

## Code map

| Path | Responsibility |
|---|---|
| `deploy/` | Pinned simulator source, robosuite patch, environment setup and checks |
| `pamm/envs/preference_tidy.py`, `pamm/interactive_env.py` | PAMM's RoboCasa task and its interactive environment |
| `pamm/interactive_session.py`, `pamm/interactive_journal.py` | Controller handoffs, branch history, checkpoints and recording |
| `pamm/robots/`, `pamm/assist.py` | Embodiment-specific control and assistance |
| `scripts/screen_rooms_v2.py`, `configs/interactive/` | Room registry, deterministic candidate generation and admission |
| `scripts/teleop_server.py`, `scripts/teleop_ui.html`, `scripts/mmagent.py` | Local collection service, browser UI and CLI |
| `scripts/augment_runner.py`, `scripts/export_lerobot.py`, `pamm/training_clean.py` | Augmentation pool, episode selection, filtering and loss masks |
| `examples/`, `tests/` | A reproducible kitchen configuration and regression tests |

From the collection directory, run `python -m pytest -q tests` in the simulator environment. The [deployment guide](deploy/README.md) describes setup for the opt-in scene tests. Keep live session directories in private storage outside version control. They contain the journals, checkpoints and metadata used for recovery.

## License

The project-specific source retains its [MIT license](LICENSE). Dependencies, patches touching upstream code, and externally downloaded assets have separate terms; see [third-party notices](THIRD_PARTY_NOTICES.md).
