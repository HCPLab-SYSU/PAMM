# PAMM Harness

A planner inspects front and wrist camera images, records object relationships, and gives bounded instructions to an action policy. The baseline sends the scene task directly to the policy. Both conditions share the simulator, starting state and evaluator.

## Installation

Use a Linux host with an EGL-capable NVIDIA driver. Run these commands from the harness directory with Python 3.11.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-pamm.lock
python -m pip install -e . --no-deps
python -m pytest -q tests
```

Install the simulation environment using the [shared simulator guide](../collection/deploy/README.md). Install the selected policy and its matching training transforms in a separate environment. For planner runs, configure the Codex runtime and an authenticated model accessible to it. Supply the executable and companion host from the same runtime installation.

## Policy adapters

| Adapter | Profile in `configs/experiments/` | Checkpoint contract |
|---|---|---|
| π0.5 MIX | `pamm_harness40.yaml` | OpenPI PAMM configuration, MIX parameters and normalization assets |
| SmolVLA | `pamm_smolvla_harness40.yaml` | LeRobot model, tokenizer, preprocessor and postprocessor, ten native actions per prediction |
| GR00T N1.5 MIX | `pamm_groot_n15_harness40.yaml` | GR00T model, experiment metadata, protocol and native action statistics, sixteen actions per prediction |

All adapters consume a 20-component state, two RGB images and a task string. The environment applies up to ten 12-component actions per inference call. The adapter resets the scene seed at each episode. Use the [training environment](../training/README.md) and the prepared Franka MIX checkpoint. Set `PAMM_PI05_CONFIG` to a local configuration module exposing `config()` to use a custom OpenPI MIX configuration.

## Site configuration

Copy the example below into an ignored `site.yaml` for each deployed policy. Run the commands from `harness/` so the relative paths point to the simulator, the OpenPI environment and the prepared Franka MIX checkpoint. The planner finds `codex` on your `PATH`.

```yaml
evaluation:
  eval_root: ../benchmark
  catalogs: [../benchmark/suites/agent40.json]
  sim_python: ../collection/.venv/bin/python
  policy_python: ../training/vendor/openpi/.venv/bin/python
  checkpoint: ../models/franka/MIX
  codex_bin: codex
planner:
  model: planner-model
```

Use `evaluation.sim_env` and `evaluation.policy_env` for shell setup scripts. Configure `environment.url` and `vla.url` to select local service ports.

```sh
export PAMM_SITE_CONFIG="$PWD/site.yaml"
pamm-harness preflight --condition baseline --config configs/experiments/pamm_harness40.yaml
pamm-harness eval --condition baseline --indices 0 --steps 20 --out outputs/check
pamm-harness eval --condition both --config configs/experiments/pamm_harness40.yaml --out outputs/paired
pamm-harness summarize --config configs/experiments/pamm_harness40.yaml --out outputs/paired
```

Use the same profile, suite, and output directory to resume an experiment. Each attempt records its inputs, action trace and evaluator report. The run manifest binds the configuration, case order and implementation digest. Select `baseline`, `harness` or `both` with `--condition`. The two 40-case review profiles enable action review for π0.5 and SmolVLA.

## Task and action review

The default evaluation writes [benchmark metrics](../benchmark/README.md#reports-and-replay) for each episode. The results table summarizes PS, PC and the normalized F/C/G/S scores by condition.

The suite supplies the task and preference by default. Set `task.instruction`, `task.preference` and optional `task.weights` to override them. See [task examples](configs/pamm-input-examples.yaml).

Configure `action_review.base_url`, `model` and `api_key_env` to use a vision-capable chat completions endpoint. Provide its key through the named environment variable. A review receives both camera views, proprioception, the current execution instruction and the candidate chunk. `max_delta` bounds continuous adjustments. `max_rotation_delta` sets a separate bound for components 3, 4, 5 and 9. A null rotation limit applies the ordinary limit to every continuous component. Gripper and mode commands use discrete signs. When a review fails, the harness logs the failure and executes the proposed chunk. Set `require_review: true` to stop execution on review failure.

The source and component attributions are in [NOTICE](NOTICE).
