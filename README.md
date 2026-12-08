<div align="center">

<p align="center">
  <img src="assets/pamm-logo.png" alt="PAMM Logo" width="320" />
</p>

# How Should Robots Act? Evaluating Preference-Aligned Mobile Manipulation

<p align="center">
  <b>Xinshuai Song</b><sup>1*</sup> &nbsp;·&nbsp;
  <b>Erqi Fang</b><sup>2*</sup> &nbsp;·&nbsp;
  <b>Qianran Sun</b><sup>1</sup> &nbsp;·&nbsp;
  <b>Han Huang</b><sup>3</sup> &nbsp;·&nbsp;
  <b>Jianheng Ye</b><sup>1</sup> &nbsp;·&nbsp;
  <b>Tao Pu</b><sup>5</sup> &nbsp;·&nbsp;
  <b>Yang Liu</b><sup>1,5†</sup> &nbsp;·&nbsp;
  <b>Liang Lin</b><sup>1,4,5</sup>
</p>

<p align="center">
  <sup>1</sup>Sun Yat-sen University &nbsp;·&nbsp;
  <sup>2</sup>Southern University of Science and Technology &nbsp;·&nbsp;
  <sup>3</sup>South China University of Technology &nbsp;·&nbsp;
  <sup>4</sup>Peng Cheng Laboratory &nbsp;·&nbsp;
  <sup>5</sup>X-Era AI Lab
</p>

<p align="center">
  <sub><sup>*</sup>Equal contribution &nbsp;&nbsp;|&nbsp;&nbsp; <sup>†</sup>Corresponding author</sub>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.02116"><img src="https://img.shields.io/badge/arXiv-2612.02116-b31b1b?logo=arxiv&logoColor=white" alt="arXiv" /></a>
  <a href="https://hcplab-sysu.github.io/PAMM/"><img src="https://img.shields.io/badge/Project_Page-PAMM-1f6feb?logo=googlechrome&logoColor=white" alt="Project Page" /></a>
  <a href="https://huggingface.co/pamm-project"><img src="https://img.shields.io/badge/Hugging_Face-pamm--project-ffd21e?logo=huggingface&logoColor=black" alt="Hugging Face Organization" /></a>
  <br />
  <a href="https://huggingface.co/datasets/pamm-project/pamm-franka-simulation"><img src="https://img.shields.io/badge/Sim_Dataset-2%2C284_Demos-2ea44f?logo=huggingface&logoColor=white" alt="Simulation Training Dataset" /></a>
  <a href="https://huggingface.co/pamm-project/pamm-franka-simulation-pi0.5"><img src="https://img.shields.io/badge/Sim_Weights-%CF%800.5_(5_Variants)-8957e5?logo=huggingface&logoColor=white" alt="Simulation pi0.5 Checkpoints" /></a>
  <a href="https://huggingface.co/datasets/pamm-project/RealRobot_G1D_Evaluation"><img src="https://img.shields.io/badge/Real_Eval-80_G1D_Trials-2ea44f?logo=huggingface&logoColor=white" alt="Real-World Evaluation Recordings" /></a>
  <a href="https://huggingface.co/pamm-project/pamm-g1d-realworld-pi0.5"><img src="https://img.shields.io/badge/Real_Weights-%CF%800.5_(4_Variants)-8957e5?logo=huggingface&logoColor=white" alt="Real-World pi0.5 Checkpoints" /></a>
</p>

<p align="center">
  <a href="#news">News</a> &nbsp;·&nbsp;
  <a href="#release-roadmap--todo">Roadmap &amp; TODO</a> &nbsp;·&nbsp;
  <a href="#overview">Overview</a> &nbsp;·&nbsp;
  <a href="#datasets--model-zoo">Datasets &amp; Models</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="#benchmark--main-results">Results</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

</div>

> **TL;DR:** Terminal success only tells you *what* a robot finished. **PAMM** (*Preference-Aligned Mobile Manipulation*) formalizes *how* a mobile manipulator navigates, stages, orders, and handles hazards across long-horizon household tasks—introducing four verifiable process preferences, history-aware trajectory metrics & dense RL rewards, **2,684 simulated and real-world long-horizon trajectories**, and a unified evaluation suite across imitation learning, process-reward RL, and language-guided control harnesses.

<p align="center">
  <img src="assets/figures/overview.webp" alt="PAMM Task Formulation, Four Process Preferences, and Benchmark Overview" width="100%" />
  <br />
  <sub><b>Figure 1:</b> PAMM holds initial poses and final storage homes fixed (<i>what</i> to achieve) while varying explicit process preferences (<i>how</i> to execute) across 2–4 spatially separated surfaces, 4–6 objects, and 2,684 long-horizon trajectories in RoboCasa and on a physical Unitree G1D.</sub>
</p>

---

## News

- **[2026-12-08]** Released the **RoboCasa simulation training dataset** (`2,284` trajectories, LeRobot v3.0), **Unitree G1D real-world evaluation recordings** (`80` physical trials), and **fine-tuned `π₀.₅` checkpoints** for both simulation and real-robot tracks on [Hugging Face (`pamm-project`)](https://huggingface.co/pamm-project).
- **[2026-12-04]** Updated the interactive [Project Page](https://hcplab-sysu.github.io/PAMM/) with full synchronized Unitree G1D hardware rollouts, simulation case studies, and interactive benchmark tables.
- **[2026-12]** Released the PAMM technical paper on [arXiv (2612.02116)](https://arxiv.org/abs/2612.02116).

---

## Release Roadmap & TODO

We are releasing all PAMM datasets, checkpoints, evaluation recordings, leaderboard infrastructure, and code in staged drops through **December 15, 2026**:

- [x] **Paper & Interactive Project Page** — [arXiv:2612.02116](https://arxiv.org/abs/2612.02116) · [hcplab-sysu.github.io/PAMM](https://hcplab-sysu.github.io/PAMM/)
- [x] **Simulation Training Dataset** (`2,284` RoboCasa trajectories, `11.48M` frames, LeRobot v3.0) — [pamm-project/pamm-franka-simulation](https://huggingface.co/datasets/pamm-project/pamm-franka-simulation)
- [x] **Simulation `π₀.₅` Fine-Tuned Weights** (`F`, `C`, `G`, `S`, `MIX` OpenPI checkpoints) — [pamm-project/pamm-franka-simulation-pi0.5](https://huggingface.co/pamm-project/pamm-franka-simulation-pi0.5)
- [x] **Real-World Evaluation Recordings** (`80` Unitree G1D trials, `320` videos & full logs) — [pamm-project/RealRobot_G1D_Evaluation](https://huggingface.co/datasets/pamm-project/RealRobot_G1D_Evaluation)
- [x] **Real-World `π₀.₅` Fine-Tuned Weights** (`F`, `C`, `G`, `S` Unitree G1D OpenPI checkpoints) — [pamm-project/pamm-g1d-realworld-pi0.5](https://huggingface.co/pamm-project/pamm-g1d-realworld-pi0.5)
- [ ] **Real-World Training Dataset** (`400` VR-teleoperated Unitree G1D demonstrations) — *Planned before **December 9, 2026***
- [ ] **Public Leaderboard** (standardized RoboCasa & real-robot submission leaderboard) — *Planned before **December 10, 2026***
- [ ] **Simulation Evaluation Recordings & Codebase** (RoboCasa benchmark environments, `pamm_eval_tasks`, history-aware evaluation metrics, RL/BC training & MCP language-guided harness code, and simulation rollout logs) — *Planned before **December 15, 2026***

---

## Overview

Existing mobile manipulation benchmarks evaluate almost exclusively on terminal goal completion—leaving intermediate staging, object ordering, efficiency, and hazard handling invisible. **PAMM** isolates execution style from endpoint difficulty by holding the initial object poses and final storage homes fixed under a single high-level instruction (e.g., *"Tidy the kitchen"*), while switching between four formal process preferences:

| Code | Preference | Behavioral Objective | Concrete Example |
| :---: | :--- | :--- | :--- |
| **`F`** | **Functional** | Co-locate and jointly stage items with complementary household uses (within `0.35 m`, stably supported) before final stowing. | Stage the cleaning spray beside the dish brush before placing them in the sink (`54` annotated functional pairs). |
| **`C`** | **Categorical** | Gather items of the same semantic category together prior to aligning and putting them away. | Group the measuring cup beside counter utensils before returning them to the drawer. |
| **`G`** | **Greedy** | Prioritize the most accessible remaining object and complete each relocation with minimal travel and no unnecessary re-grasps. | Carry the nearest cup directly to the open drawer instead of detouring to stage it. |
| **`S`** | **Safety** | Proactively resolve environmental hazards and avoid unsafe intermediate placements throughout execution. | Close a hazardous open drawer or secure fragile glassware and chemical cleaners first (`26` annotated hazard pairs). |

<p align="center">
  <img src="assets/figures/preferences.webp" alt="Same Kitchen Layout, Four Divergent Preference Trajectories" width="100%" />
  <br />
  <sub><b>Figure 2:</b> Same kitchen layout, four priorities. <b>Categorical</b> (blue) stages the cup with counter utensils before stowing; <b>Greedy</b> (orange) stows it directly; <b>Functional</b> (purple) prioritizes the matched sprayer; <b>Safety</b> (green) detours to close the hazardous open drawer first.</sub>
</p>

### Key Numbers & Findings

| Metric | Scale | Details |
| :--- | :---: | :--- |
| **Long-horizon trajectories** | **2,684** | `2,284` RoboCasa simulation demos + `400` Unitree G1D real-world demos |
| **Recorded simulation frames** | **11.48M** | `11,479,248` frames (`~161 h`, `5,026` avg. steps, `2.29` surfaces/episode) |
| **Simulated test tasks** | **234** | `161` seen-kitchen layouts (`20` kitchens) + `73` unseen-kitchen layouts (`8` kitchens) |
| **Real-world hardware trials** | **80** | `5` physical layouts × `4` preferences × `2` control modes (`direct` / `harness`) × `2` trials |

- **Terminal saturation vs. process compliance:** On identical kitchen layouts where both trajectories leave the kitchen 100% tidy, terminal Preference Satisfaction (**PS**) saturates at `100%` for both, while PAMM's continuous **Preference Compliance (PC)** sharply separates them (`83.54%` Categorical vs. `0.04%` Greedy). Blind VLM visual judging by GPT-6.2 Astra agrees with analytical PC on **`87.4%–97.4%`** of same-layout trajectory pairs.
- **Process rewards unlock long-horizon RL:** Converting PAMM's step-wise preference scores into time-discounted potential-difference rewards, Flow-SDE PPO lifts mixed-preference `π₀.₅/M` Safety PC by **`+67.42 pts`** (`8.62% → 76.04%`) and raises subgoal success (ISR) to **`48.33%–56.50%`** across all four preferences.
- **Low-level motor controllability is the zero-shot bottleneck:** Under identical observations and natural-language preference prompts, replacing a learned VLA motor policy (`π₀.₅/Astra`) with code-as-policy execution (`PyRUA-Lean/Astra`) increases Categorical PC from **`5.57%` to `52.65%`**, showing that frontier planners understand process preferences well while end-to-end VLAs struggle to follow global behavioral shifts zero-shot.

<p align="center">
  <a href="https://hcplab-sysu.github.io/PAMM/#film">
    <img src="assets/media/overview.jpg" alt="Watch the PAMM Overview Film on the Project Page" width="88%" />
  </a>
  <br />
  <sub><b>Project Film &amp; Interactive Rollouts:</b> Click the preview above to watch the full overview film, 3 RoboCasa diagnostic case studies, and 6 synchronized Unitree G1D hardware rollouts on the <a href="https://hcplab-sysu.github.io/PAMM/#episodes">PAMM Project Page</a>.</sub>
</p>

---

## Datasets & Model Zoo

All published artifacts are hosted under the [**`pamm-project`** Hugging Face organization](https://huggingface.co/pamm-project).

| Artifact | Type | Platform & Scope | Format | License | Status |
| :--- | :--- | :--- | :--- | :---: | :---: |
| [`pamm-project/pamm-franka-simulation`](https://huggingface.co/datasets/pamm-project/pamm-franka-simulation) | Training Dataset | RoboCasa Franka PandaOmron · `2,284` demos (`11.48M` frames) | LeRobot v3.0 (Parquet + AV1 MP4) | MIT | ✅ Released |
| [`pamm-project/pamm-franka-simulation-pi0.5`](https://huggingface.co/pamm-project/pamm-franka-simulation-pi0.5) | Policy Weights | RoboCasa Sim `π₀.₅` · `5` variants (`F`, `C`, `G`, `S`, `MIX`) | OpenPI JAX / Orbax (`step 29999`) | Gemma | ✅ Released |
| [`pamm-project/RealRobot_G1D_Evaluation`](https://huggingface.co/datasets/pamm-project/RealRobot_G1D_Evaluation) | Eval Recordings | Unitree G1D · `80` trials (`240` FPV + `80` TPV videos + logs) | MP4 + `artifacts.tar` (JSONL) | MIT | ✅ Released |
| [`pamm-project/pamm-g1d-realworld-pi0.5`](https://huggingface.co/pamm-project/pamm-g1d-realworld-pi0.5) | Policy Weights | Unitree G1D Real `π₀.₅` · `4` variants (`F`, `C`, `G`, `S`) | OpenPI JAX / Orbax (`step 29999`) | Gemma | ✅ Released |
| Real-World Training Dataset | Training Dataset | Unitree G1D · `400` VR-teleoperated demos | — | — | 🚧 Before Dec 9, 2026 |
| Public Leaderboard | Evaluation | Standardized RoboCasa & Real-Robot tracks | — | — | 🚧 Before Dec 10, 2026 |
| Sim Eval Recordings & Codebase | Logs & Code | Eval tasks, metrics, RL/BC & MCP harness code, sim logs | — | — | 🚧 Before Dec 15, 2026 |

### 1. Simulation Training Dataset (`pamm-franka-simulation`)

Collected via a fault-tolerant hierarchical pipeline (`69%` autonomous planner, `13%` AI recovery agent, `18%` human takeover) across `20` RoboCasa kitchens, followed by closed-loop `1:4` pose/spawn augmentation and frame-level quality masking:

| Config Directory | Code | Original | Augmented | Total Episodes | Total Frames (`20 Hz`) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `functional/` | `F` | 107 | 394 | 501 | 2,791,773 |
| `categorical/` | `C` | 121 | 448 | 569 | 3,157,979 |
| `greedy/` | `G` | 130 | 473 | 603 | 2,723,171 |
| `safety/` | `S` | 133 | 478 | 611 | 2,806,325 |
| **Total** | — | **491** | **1,793** | **2,284** | **11,479,248** |

Each preference directory is a standalone **LeRobot v3.0** dataset containing synchronized `224×224` front (`image`) and wrist (`wrist_image`) RGB videos, `20`-dim proprioceptive `state`, `12`-dim `PandaOmron` `actions`, `train_mask` (masking `4.8%` anomalous frames from imitation loss), `control_source`, and per-episode PAMM metadata (`meta/mmbh_episodes.jsonl`).

<details>
<summary><b>View Simulation Data Collection Pipeline (Figure 3)</b></summary>
<p align="center">
  <img src="assets/figures/collection.webp" alt="PAMM Fault-Tolerant Preference-Aware Data Collection Pipeline" width="96%" />
  <br />
  <sub><b>Figure 3:</b> Conflict-inducing scene generation (255 validated layouts), preference-conditioned A* + OSC planning with checkpointed retries and hierarchical recovery, and closed-loop 1:4 augmentation with quality masking.</sub>
</p>
</details>

### 2. Real-World Evaluation Recordings (`RealRobot_G1D_Evaluation`)

Records **80 physical Unitree G1D rollouts** in a `10 m²` multi-surface room (`5` layouts × `4` preferences: `functional`, `category`, `greedy`, `safe` × `2` control modes: `direct` and `harness` × `2` trials each). Each trial provides:

- **3 first-person robot cameras** (`g1d/color_0.mp4` left head, `color_1.mp4` right head, `color_2.mp4` left wrist) + **1 third-person video** (`third_person/*.mp4`)
- **`artifacts.tar`**: raw rollout logs (`g1d/raw/environment.jsonl`, `control.jsonl`, `frames.jsonl`, `observations/`, `policy_inputs/`) and, for `harness` trials, full VLM planner session logs (`planner_logs/harness.jsonl`, `trajectory.jsonl`, `obs_*.png`)

<details>
<summary><b>View Unitree G1D Physical Testbed (Figure 8)</b></summary>
<p align="center">
  <img src="assets/figures/environment.webp" alt="Unitree G1D Physical Hardware Testbed and Household Objects" width="96%" />
  <br />
  <sub><b>Figure 8:</b> Physical test arena, Unitree G1D mobile manipulator, storage furniture, and representative household objects used for the 400 demonstrations and 80 evaluation trials.</sub>
</p>
</details>

### 3. Fine-Tuned `π₀.₅` Checkpoints (Sim & Real)

All checkpoints are full behavior-cloning fine-tunes from Physical Intelligence's `pi05_base` (saved at step `29999`), packaged as standalone OpenPI JAX/Orbax inference trees with matching `norm_stats.json` and a self-contained `pamm_policy.py` loader:

| Repository | Variants | Visual Inputs (`uint8` RGB) | State Input | Action Output | Control Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [`pamm-franka-simulation-pi0.5`](https://huggingface.co/pamm-project/pamm-franka-simulation-pi0.5) | `F/`, `C/`, `G/`, `S/`, `MIX/` | `observation/image`, `observation/wrist_image` (`224×224`) | `20`-dim `float32` | `(10, 12)` | RoboCasa `PandaOmron` at `20 Hz`; batch size `80`, cosine lr `2.5e-5 → 2.5e-6` |
| [`pamm-g1d-realworld-pi0.5`](https://huggingface.co/pamm-project/pamm-g1d-realworld-pi0.5) | `F/`, `C/`, `G/`, `S/` | `color_0` (front), `color_2` (left wrist) (`224×224`) | `11`-dim `float32` (`7` arm + gripper + torso + base `vx, vyaw`) | `(30, 10)` (`7` abs arm + gripper + base `vx, vyaw`) | Unitree G1D at `30 Hz` (executes up to first `10` steps per chunk); default prompt: `"tidy the tables and cabinets"` |

---

## Quick Start

### 1. Load a Simulation Demonstration (LeRobot v3.0)

Install `lerobot==0.7.0` and the Hugging Face CLI, download a preference directory (e.g., `functional/`), and inspect frames:

```bash
hf download pamm-project/pamm-franka-simulation \
  --repo-type dataset --include "functional/**" --local-dir ./pamm-sim-data
```

```python
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset

root = Path("pamm-sim-data/functional").resolve()
ds = LeRobotDataset("pamm_franka", root=root, episodes=[0])
frame = ds[0]

print(frame["task"])
print(frame["image"].shape, frame["state"].shape, frame["actions"].shape)
# (3, 224, 224), (20,), (12,)
```

> **Compatibility note:** The published simulation dataset uses **LeRobot v3.0** episode indices and AV1 MP4 shards (original paper training runs used LeRobot v2.1 PNG observations). Exclude frames with `train_mask == 0` from imitation losses.

### 2. Run Inference with a Fine-Tuned `π₀.₅` Checkpoint

Set up the [OpenPI JAX environment](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479#installation) and authenticate `hf` with a Hugging Face account.

<details open>
<summary><b>Simulation Policy (<code>pamm-franka-simulation-pi0.5</code>)</b></summary>

```bash
hf download pamm-project/pamm-franka-simulation-pi0.5 \
  --include "G/*" "pamm_policy.py" --local-dir ./pamm-franka
cd pamm-franka
```

```python
import numpy as np
from pamm_policy import load_policy

policy = load_policy(".", "G")  # choices: "F", "C", "G", "S", "MIX"
observation = {
    "observation/image": np.zeros((224, 224, 3), dtype=np.uint8),
    "observation/wrist_image": np.zeros((224, 224, 3), dtype=np.uint8),
    "observation/state": np.zeros(20, dtype=np.float32),
    "prompt": "Tidy the kitchen.",
}
actions = policy.infer(observation)["actions"]
assert actions.shape == (10, 12)
```

</details>

<details>
<summary><b>Real-World Unitree G1D Policy (<code>pamm-g1d-realworld-pi0.5</code>)</b></summary>

```bash
hf download pamm-project/pamm-g1d-realworld-pi0.5 \
  --include "G/*" "pamm_policy.py" --local-dir ./pamm-g1d
cd pamm-g1d
```

```python
import numpy as np
from pamm_policy import load_policy

policy = load_policy(".", "G")  # choices: "F", "C", "G", "S"
observation = {
    "color_0": np.zeros((224, 224, 3), dtype=np.uint8),
    "color_2": np.zeros((224, 224, 3), dtype=np.uint8),
    "state": np.zeros(11, dtype=np.float32),
    "prompt": "tidy the tables and cabinets",
}
actions = policy.infer(observation)["actions"]
assert actions.shape == (30, 10) and np.isfinite(actions).all()
```

</details>

### 3. Download & Inspect a Real-World Evaluation Trial

```bash
trial="greedy/layout_01/harness/20261123-190137-347280"
hf download pamm-project/RealRobot_G1D_Evaluation --repo-type dataset \
  --include "$trial/**" --local-dir ./realrobot
tar -xf "./realrobot/$trial/artifacts.tar" -C "./realrobot/$trial"
# Inference & planner logs are now under:
#   ./realrobot/$trial/g1d/raw/environment.jsonl
#   ./realrobot/$trial/planner_logs/harness.jsonl
```

---

## Benchmark & Main Results

### Evaluation Metrics

PAMM decouples **task competence** from **process preference alignment**:

- **`SR` / `SPL`** — Full-task terminal success rate and path efficiency against a preference-independent reference distance.
- **`ISR` / `CSR`** — Independent per-object subgoal return rate (`ISR`) and prerequisite-weighted conditional subgoal success (`CSR`).
- **`PS` / `PC`** — Terminal Preference Satisfaction (`PS`) vs. history-aware continuous **Preference Compliance (`PC`)** integrated across the execution horizon (normalized by actual duration on success and full budget on failure to prevent reward hacking).
- **`Col↓`** *(real robot)* — Average collision events per trial.

### Main Results Summary (RoboCasa Simulation, Paper Table 1)

Selected key metrics (`SR / ISR / PC`, all in `% ↑`). See the expandable full tables below or explore the interactive charts on the [Project Page](https://hcplab-sysu.github.io/PAMM/#results).

| Paradigm & Method | Functional (`SR / ISR / PC`) | Categorical (`SR / ISR / PC`) | Greedy (`SR / ISR / PC`) | Safety (`SR / ISR / PC`) |
| :--- | :---: | :---: | :---: | :---: |
| **(a) Imitation Learning (per-preference BC)** | | | | |
| `π₀.₅` | **1.87** / **29.53** / **34.44** | **3.31** / **26.71** / **30.93** | **7.69** / **42.09** / 12.51 | **8.27** / **35.66** / **66.47** |
| `GR00T N1.5` | 0.00 / 11.90 / 29.12 | 0.00 / 6.43 / 23.70 | 0.00 / 8.32 / **41.67** | 0.00 / 16.00 / 62.45 |
| `SmolVLA` | 0.00 / 4.02 / 27.67 | 0.00 / 4.66 / 19.60 | 0.00 / 7.29 / 3.15 | 0.00 / 11.02 / 49.54 |
| `Light-WAM` | 0.00 / 0.65 / 26.19 | 0.00 / 0.74 / 22.15 | 0.00 / 0.62 / 17.60 | 0.00 / 0.77 / 46.12 |
| `GR00T N1.7` | 0.00 / 0.00 / 27.45 | 0.00 / 0.00 / 17.68 | 0.00 / 0.00 / 3.76 | 0.00 / 0.00 / 52.67 |
| **(b) Process-Reward RL (from Mix `/M`)** | | | | |
| `π₀.₅/M` *(mixed baseline)* | 1.87 / 26.81 / 23.68 | 0.00 / 24.49 / 35.22 | 0.00 / 25.00 / 4.78 | 0.00 / 19.44 / 8.62 |
| **`π₀.₅/RL`** *(Flow-SDE PPO)* | **11.11** / **52.04** / **38.30** | **5.88** / **52.35** / **42.91** | **10.00** / **48.33** / 4.41 | **10.00** / **56.50** / **76.04** |
| `SmolVLA/RL` *(Residual PPO)* | 0.00 / 7.62 / 12.32 | 0.00 / 5.42 / 16.26 | 0.00 / 7.29 / **18.88** | 0.00 / 8.26 / 14.38 |
| **(c) Zero-Shot Language-Guided Control** | | | | |
| `π₀.₅` + Harness | **5.56** / 22.04 / 2.71 | 0.00 / 17.27 / 6.05 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 2.43 |
| `π₀.₅/Astra` *(+ GPT-6 Astra Review)* | **5.56** / 26.67 / 7.87 | 0.00 / 2.08 / 5.57 | 0.00 / 5.56 / 0.41 | 0.00 / 0.00 / 2.81 |
| `π₀.₅/Opus` *(+ Claude Opus 5.5 Review)* | **5.56** / 27.78 / 6.13 | 0.00 / 1.52 / 3.73 | 0.00 / 2.78 / 0.20 | 0.00 / 0.00 / 2.66 |
| **`PyRUA-Lean/Astra`** *(Code-as-Policy)* | 0.00 / **43.43** / **45.69** | **9.09** / **46.52** / **52.65** | 0.00 / **18.61** / **1.05** | 0.00 / **24.67** / **35.69** |

### Real-World Hardware Evaluation (Unitree G1D, 80 Trials, Paper Table 8)

| Preference | Control Mode | SR↑ | ISR↑ | CSR↑ | PC↑ | PS↑ | Col↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Functional** | Direct `π₀.₅` / + Harness | 0.00 / 0.00 | **6.50** / 2.50 | **1.43** / 0.63 | **16.59** / 10.67 | 45.00 / 45.00 | 1.00 / **0.60** |
| **Categorical** | Direct `π₀.₅` / + Harness | 0.00 / 0.00 | **15.50** / 6.50 | **5.35** / 1.43 | **9.47** / 7.83 | 25.00 / **35.00** | **0.30** / 0.50 |
| **Greedy** | Direct `π₀.₅` / + Harness | 0.00 / 0.00 | **25.50** / 8.50 | **25.50** / 8.50 | **10.06** / 3.31 | **24.50** / 8.50 | 0.90 / **0.20** |
| **Safety** | Direct `π₀.₅` / + Harness | 0.00 / 0.00 | **4.50** / 0.00 | **4.50** / 0.00 | **21.54** / 12.15 | **57.50** / 50.00 | 0.10 / 0.10 |

<details>
<summary><b>Expand Complete Metric Breakdown (SPL, CSR, PS for Table 1)</b></summary>

#### Table 1(b) Full Metrics — Mixed Baselines & Process-Reward RL (`% ↑`)

| Method | F (`SR/SPL/ISR/CSR/PC/PS`) | C (`SR/SPL/ISR/CSR/PC/PS`) | G (`SR/SPL/ISR/CSR/PC/PS`) | S (`SR/SPL/ISR/CSR/PC/PS`) |
| :--- | :---: | :---: | :---: | :---: |
| `π₀.₅/M` | 1.87 / 0.54 / 26.81 / 23.22 / 23.68 / 25.44 | 0.00 / 0.00 / 24.49 / 14.50 / 35.22 / 36.93 | 0.00 / 0.00 / 25.00 / 15.00 / 4.78 / 6.88 | 0.00 / 0.00 / 19.44 / 13.45 / 8.62 / 9.13 |
| `SmolVLA/M` | 0.00 / 0.00 / 5.67 / 4.34 / 8.22 / 10.27 | 0.00 / 0.00 / 4.97 / 3.16 / 13.33 / 14.53 | 0.00 / 0.00 / 5.59 / 2.28 / 14.12 / 16.22 | 0.00 / 0.00 / 5.18 / 3.20 / 9.27 / 12.11 |
| `GR00T N1.5/M` | 0.00 / 0.00 / 15.30 / 13.42 / 26.24 / 26.37 | 0.00 / 0.00 / 8.33 / 7.82 / 20.09 / 21.58 | 0.00 / 0.00 / 6.71 / 4.43 / 9.53 / 13.57 | 0.00 / 0.00 / 9.12 / 8.62 / 6.89 / 7.32 |
| **`π₀.₅/RL`** | **11.11 / 2.34 / 52.04 / 34.32 / 38.30 / 43.52** | **5.88 / 3.22 / 52.35 / 30.53 / 42.91 / 51.41** | **10.00 / 1.98 / 48.33 / 32.24** / 4.41 / 7.11 | **10.00 / 4.11 / 56.50 / 51.42 / 76.04 / 81.67** |
| `SmolVLA/RL` | 0.00 / 0.00 / 7.62 / 6.28 / 12.32 / 15.13 | 0.00 / 0.00 / 5.42 / 4.63 / 16.26 / 18.41 | 0.00 / 0.00 / 7.29 / 6.96 / **18.88 / 19.25** | 0.00 / 0.00 / 8.26 / 6.48 / 14.38 / 16.77 |

For the complete set of ablations and full Table 1(a)/(c) numbers, please refer to the [paper PDF](https://arxiv.org/pdf/2612.02116) or the interactive table viewer on the [Project Page](https://hcplab-sysu.github.io/PAMM/#results).

</details>

---

## Repository Status

This repository currently serves the [PAMM Project Page](https://hcplab-sysu.github.io/PAMM/) (`index.html`, `assets/`) and tracks all released datasets and model checkpoints. The full benchmark codebase—including RoboCasa task environments, history-aware evaluation metrics, training/RL scripts, and the MCP language-guided control harness—will be released in this repository **before December 15, 2026**.

---

## Citation

If you find PAMM useful in your research, please consider citing our paper:

```bibtex
@article{song2026pamm,
  title   = {How Should Robots Act? Evaluating Preference-Aligned Mobile Manipulation},
  author  = {Song, Xinshuai and Fang, Erqi and Sun, Qianran and Huang, Han and
             Ye, Jianheng and Pu, Tao and Liu, Yang and Lin, Liang},
  journal = {arXiv preprint arXiv:2612.02116},
  year    = {2026},
  doi     = {10.48550/arXiv.2612.02116}
}
```

---

## Acknowledgements & License

- **Acknowledgements:** PAMM builds upon [RoboCasa](https://robocasa.ai/), [OpenPI (`π₀.₅`)](https://github.com/Physical-Intelligence/openpi), [LeRobot](https://github.com/huggingface/lerobot), and the Unitree G1D mobile manipulation platform.
- **License:**
  - Released datasets ([`pamm-franka-simulation`](https://huggingface.co/datasets/pamm-project/pamm-franka-simulation) and [`RealRobot_G1D_Evaluation`](https://huggingface.co/datasets/pamm-project/RealRobot_G1D_Evaluation)) are licensed under the **MIT License**.
  - Fine-tuned `π₀.₅` checkpoints ([`pamm-franka-simulation-pi0.5`](https://huggingface.co/pamm-project/pamm-franka-simulation-pi0.5) and [`pamm-g1d-realworld-pi0.5`](https://huggingface.co/pamm-project/pamm-g1d-realworld-pi0.5)) are distributed under the upstream **Gemma Terms of Use**.
  - Third-party simulator assets are distributed separately under their respective licenses.
