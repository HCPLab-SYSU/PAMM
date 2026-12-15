# Screen, collect, recover

Run commands from the `collection/` directory in the [simulator environment](../deploy/README.md). Use a **local filesystem** for live sessions, with space for snapshots as well as final exports. Use separate output directories for each robot and collection campaign.

## Screen a catalog

```bash
mkdir -p runs
python -m scripts.screen_rooms_v2 --registry configs/interactive/room_registry_v2_4obj.json \
    --root "$PWD/runs/screen-4" --parallel 1 --gpus 0
```

Choose a GPU and start with one worker. Registries are also available for five and six objects. Each registry assigns kitchens to train or test, proposes object layouts and robot starts, and checks reachability and divergence between the competing preferences’ first decisions. Each layout can have four target requests. `catalog.json` records admitted requests, `expected_room_identity`, `expected_initial_state_id` and the admission revision. Screening failures stay in the workspace. Give each writer its own screening root and resume with the same code, configuration and assets. Collection and export inherit the catalog splits.

## Local web collection

```bash
umask 077
mkdir -p runs/collection/private
python -m scripts.teleop_server --host 127.0.0.1 --port 5700 --gpu 0 \
    --requests configs/interactive/requests.json \
    --scene-pool "$PWD/runs/collection/pool.json" \
    --room-catalog "$PWD/runs/screen-4/catalog.json" \
    --output "$PWD/runs/collection/sessions" \
    --token-file "$PWD/runs/collection/private/access-token" \
    --max-sessions 1 --max-warm 0 --no-preheat --max-background 1
```

For collection, use a catalog of admitted requests. For a UI connectivity check with the bundled examples, omit `--scene-pool` and `--room-catalog` and set `--max-background 0`. The service creates the token file on first use. Enter its contents in the UI at `http://127.0.0.1:5700`. Keep the listener on loopback and use an authenticated tunnel for remote access.

The simulator runs in a worker process. The background driver parks at difficult steps. An operator can claim the scene through the browser or [CLI](AGENT_GUIDE.md), inspect camera views, run an assist, rewind and return control. The export records the controller for each action. New sessions require an available slot, memory and disk space. Reuse the same output directory and pool to resume a collection. Re-screen after source changes to generate a catalog with the current admission revision.

## What to keep

A session directory contains `session.json`, `events.jsonl`, checkpoints and snapshots. Each `exports/<job>/` directory contains a manifest and trajectory. The simulator checks completion against the task state. The session store also retains failed or abandoned runs. For successful augmentations, intermediate snapshots can be pruned after export.

Load checkpoints from trusted session stores. Keep live pools, tokens, journals, debug logs and raw manifests in private storage. Manifests can include operator names, source jobs, hostnames and local paths. Continue with [augmentation and export](export.md).
