# Train and run π0.5

Franka simulation policies receive two RGB views and a 20-dimensional state and predict ten 12-dimensional actions. Unitree G1D policies receive front and left-wrist RGB, an 11-dimensional state and a task instruction. They predict thirty 10-dimensional fixed-lift actions. Single-preference runs use Functional (F), Categorical (C), Greedy (G) or Safety (S). The Franka MIX sampler assigns one preference to each original scene family.

## Environment

Run the following from the project root on a CUDA Linux host with Python 3.11 and uv. The training environment uses the source and dependency lock in [vendor/openpi](vendor/openpi).

```sh
(cd training/vendor/openpi && GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen)
source training/vendor/openpi/.venv/bin/activate
export PI05_INITIAL_PARAMS="$PWD/models/pi05_base/params"
```

Initialize training with the native [π0.5 base](https://www.physicalintelligence.company/blog/pi05). The released PAMM checkpoints can be used directly for evaluation.

## Franka simulation

Download a preference split from the [Franka dataset](https://huggingface.co/datasets/pamm-project/pamm-franka-simulation). The indexer prepares per-episode numeric tables and keeps camera streams in their downloaded location.

```sh
source training/simulation/env.sh
hf download pamm-project/pamm-franka-simulation --repo-type dataset --include 'greedy/*' --local-dir datasets/franka
python training/public_data.py franka G datasets/franka/greedy "$PI05_DATA_ROOT/pamm/franka_tidy_G"
python training/simulation/tools/prepare.py G
python training/simulation/train.py --preference G
```

For [locally collected demonstrations](../collection/docs/export.md), use `collection/runs/export/greedy` as the source directory in the same `public_data.py` command. Select the matching preference code and directory for each policy. After preparing all four splits, run `python training/simulation/tools/mixed_bc.py prepare` followed by `python training/simulation/train.py --preference MIX`. Resume with the same experiment name and `--resume`.

## Unitree G1D

The [G1D dataset](https://huggingface.co/datasets/pamm-project/pamm-g1d-realworld) stores three camera views. The policy selects color_0 and color_2. Training computes the seven arm deltas from the observed joints and uses the published fixed-lift gripper and base channels.

```sh
source training/real_robot/env.sh
hf download pamm-project/pamm-g1d-realworld --repo-type dataset --include 'greedy/*' --local-dir datasets/g1d
python training/public_data.py g1d G datasets/g1d/greedy "$REAL_ROBOT_PI05_ROOT/data/G"
python training/real_robot/scripts/public_stats.py G
python training/real_robot/scripts/train.py --preference G
```

## Run a published checkpoint

The checkpoint command selects the model revision and its matching normalization statistics. Keep the Hugging Face cache or the directory passed to `--source` available while using the prepared checkpoint.

```sh
python training/checkpoint.py franka MIX models/franka/MIX
python training/checkpoint.py g1d G models/g1d/G
python training/infer.py g1d G models/g1d/G observation.npz
```

Supply a named NumPy archive with `state`, `color_0`, `color_2`, and a scalar string `prompt` for G1D. For Franka use `observation/state`, `observation/image`, `observation/wrist_image`, and `prompt`. Camera images are HWC uint8 arrays. The [Harness](../harness/README.md) uses the prepared Franka MIX checkpoint for paired evaluation.
