# PAMM Benchmark

PAMM evaluates mobile manipulation policies in simulated kitchens. A layout fixes the physical starting state. A request pairs that layout with one target preference. The policy receives two 224 × 224 RGB views, a 20-component state and a task instruction, and returns native 12-component actions. The environment executes controls at 20 Hz.

| Suite | Layouts | Requests | Evaluation |
|---|---:|---:|---|
| `seen161` | 161 | 644 | Seen layout. Each layout has Functional (F), Categorical (C), Greedy (G) and Safety (S) targets. The `training_demonstration` flag identifies the 491 requests with a demonstration for that specific target. |
| `agent40` | 25 | 40 | Cases 00–19 evaluate all four targets on five of the 73 held-out layouts. Cases 20–39 each evaluate one selected target on a seen layout. Scores are reported separately for the two groups. |

To ensure fair evaluation, PAMM keeps the remaining 68 held-out layouts and their corresponding demonstrations private.

## Agent case catalog

The evaluator reads the 40 entries in the `requests` array of [the agent40 catalog](suites/agent40.json) in order. To run one case, pass its `id` to `pamm-eval --suite agent40 --requests`. To reset its scene directly, pass its `config` object to `pamm.policy_contract.open_env`. This object contains the episode, seeds, target preference, expected initial state and control budget.

## Installation and assets

Follow the [shared simulator installation](../collection/deploy/README.md). The collection and benchmark use the same RoboCasa revisions, Panda gripper and assets.

## Run an installation check

In one terminal, start the stationary diagnostic policy. In a second terminal, activate the environment and run a short evaluation.

```sh
python -m benchmark.scripts.check_policy --port 5595
```

```sh
pamm-list --suite agent40
pamm-eval --suite agent40 --limit 1 --steps 2 --policy-url http://127.0.0.1:5595 --out runs/check --export
pamm-score runs/check/human-v2-4obj-r9311000-FxC-F/trajectory --out runs/rescore
```

A short budget checks installation, policy transport, simulation and scoring. For benchmark measurements, use the suite's native control budgets of 14,000, 17,000 and 20,000 steps for four, five and six objects.

## Evaluate a policy

Serve a GET response with a JSON policy identity and integer `horizon`. POST accepts an NPZ packet with `observation/image`, `observation/wrist_image`, `observation/state` and `prompt`. Respond with an NPZ packet containing an `actions` array of shape `(horizon, 12)` and scalar `inference_seconds`. The evaluator executes up to `--chunk` actions per query, defaults to ten, and applies the native gripper and control-mode convention. The diagnostic server is an executable protocol example.

```sh
pamm-eval --suite seen161 --target F --policy-url http://127.0.0.1:5595 --out runs/seen-f --export --spl --ne
pamm-eval --suite agent40 --policy-url http://127.0.0.1:5595 --out runs/agents --export --spl --ne
```

Select individual request IDs with `--requests`. Each reset verifies the expected room and initial state. Reusing the output directory with matching settings resumes completed episodes. Use `--shard i/n` for disjoint workers. A truncated evaluation needs a separate output directory from a full-budget evaluation.

## Reports and replay

Each request directory contains a report, \`metrics.json\`, \`metrics_trace.jsonl\` and \`metrics_evidence.json\`. The report stores the final normalized F/C/G/S scores under \`metrics.paper.normalized\`. PS is the final weighted utility. PC divides the sum of control-step utilities by the executed length on success and the full step budget on failure.

Functional measures the largest connected cluster observed simultaneously in each affinity group. An edge joins stable, released objects on supports at a distance strictly below 0.35 m. The score retains each group's peak size. Greedy combines the number of takes and the reference-to-executed path ratio for each object.

Use \`--export\` to retain the trajectory and \`--video\` to save the rollout. Keep the sibling `replay_models` directory with the trajectory. The root summary groups results by target and object count and reports the two Agent cohorts. Scene initialization errors are listed separately. `--spl` computes a planar path reference and `--ne` measures navigation endpoint error. Offline geometry scoring uses the same simulator and assets. Cached references use a source and geometry fingerprint. Record the suite, revision, policy identity, budget, target and metric options with published measurements.

The benchmark source license is in [LICENSE](LICENSE). The robosuite patch carries its [upstream license](../collection/licenses/robosuite.txt).

