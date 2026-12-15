# Optional G1-D simulation

The G1-D adapter uses a built G1-D + Dex1-1 model in the [shared simulation environment](../deploy/README.md). Set `PAMM_G1D_ASSET_DIR` to the authorized model directory and `PAMM_ROBOT=G1DDex1`. Screen the Franka catalog for G1-D grasp and placement feasibility before creating a G1-D collection pool.

```bash
python -m scripts.make_g1d_inputs runs/screen-4/catalog.json runs/g1d/input.json
PAMM_ROBOT=G1DDex1 python -m scripts.screen_g1d runs/g1d/results.jsonl runs/g1d/input.json
python -m scripts.make_g1d_inputs runs/screen-4/catalog.json runs/g1d/catalog.json \
  --results runs/g1d/results.jsonl
```

The first command groups the target preferences by layout. The second checks grasp and home-placement plans for each object. The last command requires one result per input layout and retains all target requests for layouts that pass. The screen resumes completed layout IDs. Start a new results file for each input catalog or asset revision. For collection, use the Franka UI command in `collection.md` with the G1-D catalog, a dedicated session directory and pool, and `PAMM_ROBOT=G1DDex1`.

Export with `--robot G1DDex1` to a dedicated dataset directory. The streams use the head camera and active wrist camera at 30 Hz. The features are `state` (38), `actions` (13) and `command_prev` (38).
