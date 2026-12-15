# Augment and export demonstrations

## Pose augmentation

Use successful original sessions from a trusted local collection store. Each has `session.json` and at least one successful job under `exports/`. List the source sessions in `runs/sources.json` using absolute paths or paths relative to the working directory.

```json
[{"session":"runs/collection/sessions/SESSION_ID", "cap":4}]
```

```bash
python -m scripts.augment_runner build --sources runs/sources.json --pool runs/aug-pool.json \
  --kinds objects,robot,both
python -m scripts.augment_runner run --pool runs/aug-pool.json --out runs/aug --max 1
```

`objects` perturbs object poses on their supports, `robot` resamples the base start, and `both` applies both perturbations. The autopilot re-executes each task. The augmentation pool records sources, seeds, perturbation kinds and failure reasons. Successful runs produce accepted exports. Keep catalog and augmentation pools separate. Use local disk for frames and journals. The runner waits for the configured free-memory budget. Test one entry before adding workers.

## LeRobot v3 export

Run the commands below from `collection/` with the simulation environment active. The simulator renders the recorded MuJoCo states. The Python 3.12 writer encodes both views as AV1 and writes a LeRobot v3.0 dataset per preference.

```bash
export PAMM_RENDER_PYTHON="$(python -c 'import sys; print(sys.executable)')"
python3.12 -m venv .venv-export
W="$PWD/.venv-export/bin/python"
"$W" -m pip install -r deploy/requirements-export.txt
"$W" -m scripts.export_lerobot --roots runs/collection/sessions \
  --catalogs runs/screen-4/catalog.json --split train --target G \
  --out runs/export --workers 1
```

Use `--dry-run` to preview selection. Add `runs/aug/sessions` to `--roots` to include pose variants. Each original can contribute up to four pose variants by default. `--textures N` adds N renderings of each selected trajectory.

The output directories for F, C, G and S are `functional/`, `categorical/`, `greedy/` and `safety/`. Each contains LeRobot tables under `data/` and `meta/`, camera streams under `videos/`, and episode annotations in `meta/papamm_episodes.jsonl`. The sibling `.<preference>.export/` directory holds the local selection plan and rejection records. Keep it for resuming the export.

Use `--limit N` to write a batch of N episodes and `--resume` to continue the same selection. `--overwrite` replaces the selected dataset after the new export completes. `--workers` controls parallel rendering and `--tmp` selects temporary frame storage.

### Franka data

Franka demonstrations run at 20 Hz. Each row pairs the pre-action `image` and `wrist_image` views (224 × 224 RGB) and 20-element `state` with a 12-element `actions` vector. The exporter checks preference decisions, keeps the first ten frames of each idle stretch, preserves falling-object motion and sets `train_mask` to zero on problem frames. The table also records control source, contact and quality flags.

To prepare the exported Greedy split, run the following from the repository root in the [training environment](../../training/README.md).

```bash
source training/simulation/env.sh
python training/public_data.py franka G collection/runs/export/greedy "$PI05_DATA_ROOT/pamm/franka_tidy_G"
python training/simulation/tools/prepare.py G
```

For G1-D simulation, select `--robot G1DDex1` and a separate output root. See [G1-D dataset notes](g1d_dataset_notes.md) for its state, action and camera conventions.
