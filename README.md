<div align="center">

<img src="assets/pamm-logo.png" alt="PAMM Logo" width="320" />

<h2 align="center">PAMM: How Should Robots Act? Evaluating Preference-Aligned Mobile Manipulation</h2>

<p align="center">
  <sub>Sun Yat-sen University &nbsp;·&nbsp; SUSTech &nbsp;·&nbsp; SCUT &nbsp;·&nbsp; Peng Cheng Laboratory &nbsp;·&nbsp; X-Era AI Lab</sub>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.02116"><img src="https://img.shields.io/badge/arXiv-2612.02116-b31b1b?logo=arxiv&logoColor=white" alt="arXiv" /></a>
  <a href="https://hcplab-sysu.github.io/PAMM/"><img src="https://img.shields.io/badge/Project_Page-PAMM-1f6feb?logo=googlechrome&logoColor=white" alt="Project Page" /></a>
  <a href="https://huggingface.co/pamm-project"><img src="https://img.shields.io/badge/Hugging_Face-pamm--project-ffd21e?logo=huggingface&logoColor=black" alt="Hugging Face Organization" /></a>
  <a href="https://huggingface.co/spaces/pamm-project/leaderboard"><img src="https://img.shields.io/badge/Leaderboard-PAMM-4f46e5?logo=huggingface&logoColor=white" alt="PAMM Leaderboard" /></a>
</p>

</div>

<p align="center">
  <a href="https://hcplab-sysu.github.io/PAMM/#film">
    <img src="assets/media/overview.jpg" alt="Watch the PAMM Overview Film on the Project Page" width="88%" />
  </a>
</p>

<p align="center"><em>Click above to watch the project film and synchronized RoboCasa &amp; Unitree G1D rollouts on the <a href="https://hcplab-sysu.github.io/PAMM/#film">PAMM Webpage</a>.</em></p>

## News

- **December 18, 2026** — The PAMM benchmark is now live on [PhyAgentOS](https://github.com/PhyAgentOS/PhyAgentOS-core). Use the `pamm` skill to run evaluations.
- **December 15, 2026** — Released the PAMM codebase, including [simulation data collection](collection/README.md), [π₀.₅ behavior cloning and inference](training/README.md), [the evaluation benchmark](benchmark/README.md), and [the Agent Harness](harness/README.md).
- **December 9, 2026** — Released the [real-world Unitree G1D training dataset](https://huggingface.co/datasets/pamm-project/pamm-g1d-realworld) (`402` VR-teleoperated demonstrations, `1.09M` frames, LeRobot v3.0) on [Hugging Face](https://huggingface.co/pamm-project).
- **December 8, 2026**
  - Launched the interactive [**PAMM Leaderboard**](https://huggingface.co/spaces/pamm-project/leaderboard) on Hugging Face Spaces, unifying Fine-tuned and Language-guided tracks under the calibrated `PAMM-Score`.
  - Released the [simulation training dataset](https://huggingface.co/datasets/pamm-project/pamm-franka-simulation) (`2,284` RoboCasa trajectories), [simulation `π₀.₅` weights](https://huggingface.co/pamm-project/pamm-franka-simulation-pi0.5), [real-world Unitree G1D evaluation recordings](https://huggingface.co/datasets/pamm-project/RealRobot_G1D_Evaluation) (`80` trials), and [real-world `π₀.₅` weights](https://huggingface.co/pamm-project/pamm-g1d-realworld-pi0.5) on [Hugging Face](https://huggingface.co/pamm-project).
- **December 4, 2026** — Updated the interactive [project page](https://hcplab-sysu.github.io/PAMM/) with full synchronized Unitree G1D rollouts, simulation case studies, and benchmark tables.
- **December 2026** — Released the [PAMM paper](https://arxiv.org/abs/2612.02116) on arXiv.

## ✨ Highlights

<p align="center">
  <img src="assets/figures/overview.webp" alt="Overview of PAMM" width="88%" />
</p>

<p align="center"><em>Overview of PAMM. Under a shared terminal arrangement (what to finish), PAMM formalizes four explicit process preferences (how to act) across 2–4 spatially separated surfaces, 4–6 objects, and 2,684 long-horizon trajectories in RoboCasa simulation and on a physical Unitree G1D.</em></p>

> Terminal success only tells you **what** a robot finished—hiding staging order, detours, re-grasps, and hazard exposure. **PAMM** holds initial layouts and storage goals fixed to turn explicit human process preferences into verifiable intermediate states, continuous trajectory metrics, dense RL rewards, and a unified sim-and-real benchmark.

- 🎯 **Four verifiable process preferences** — **Functional (`F`)**, **Categorical (`C`)**, **Greedy (`G`)**, and **Safety (`S`)** under identical initial layouts and terminal homes, with deliberate conflicts across `54` functional pairs and `26` hazard pairs.
- 📐 **History-aware metrics & dense RL rewards** — continuous **Preference Compliance (`PC`)** separates divergent trajectories even when terminal satisfaction saturates at `100%` (`83.54%` vs. `0.04%`; `87.4%–97.4%` agreement with blind VLM video judging) and converts directly into time-discounted RL rewards.
- 📦 **2,684 long-horizon sim & real trajectories** — The paper reports `2,284` RoboCasa trajectories (`11.48M` frames across `20` kitchens via `69%` auto / `13%` AI / `18%` human recovery + closed-loop augmentation) and `400` VR-teleoperated Unitree G1D demonstrations.
- ⚡ **Process-reward RL unlocks long-horizon adaptation** — Flow-SDE PPO lifts mixed-preference `π₀.₅/M` Safety `PC` by **`+67.42 pts`** (`8.62% → 76.04%`) and doubles `ISR` to **`48.33%–56.50%`** across all four preferences.
- 🧭 **Isolating the semantic–motor controllability gap** — under identical text prompts, replacing learned VLA execution (`π₀.₅/Astra`) with code-as-policy (`PyRUA-Lean/Astra`) raises Categorical `PC` from **`5.57% → 52.65%`**, pinpointing low-level motor controllability as the zero-shot bottleneck.
- 🤖 **Physical Unitree G1D evaluation** — `80` real-world trials across `5` layouts, `4` preferences, and direct vs. VLM-harness control, revealing thermal latency trade-offs, sim-to-real Safety difficulty inversion, and emergent stabilization behaviors.

## 📋 Release Roadmap & TODO

- [x] **Simulation Training Dataset** (`2,284` RoboCasa trajectories, `11.48M` frames, LeRobot v3.0) — [pamm-project/pamm-franka-simulation](https://huggingface.co/datasets/pamm-project/pamm-franka-simulation)
- [x] **Simulation `π₀.₅` Fine-Tuned Weights** (`F`, `C`, `G`, `S`, `MIX` OpenPI checkpoints) — [pamm-project/pamm-franka-simulation-pi0.5](https://huggingface.co/pamm-project/pamm-franka-simulation-pi0.5)
- [x] **Real-World Evaluation Recordings** (`80` Unitree G1D trials, `320` videos & logs) — [pamm-project/RealRobot_G1D_Evaluation](https://huggingface.co/datasets/pamm-project/RealRobot_G1D_Evaluation)
- [x] **Real-World `π₀.₅` Fine-Tuned Weights** (`F`, `C`, `G`, `S` Unitree G1D OpenPI checkpoints) — [pamm-project/pamm-g1d-realworld-pi0.5](https://huggingface.co/pamm-project/pamm-g1d-realworld-pi0.5)
- [x] **Public Leaderboard** (Fine-tuned & Language-guided tracks, calibrated `PAMM-Score`) — [pamm-project/leaderboard](https://huggingface.co/spaces/pamm-project/leaderboard)
- [x] **Real-World Training Dataset** (`402` VR-teleoperated Unitree G1D demonstrations) — [pamm-project/pamm-g1d-realworld](https://huggingface.co/datasets/pamm-project/pamm-g1d-realworld)
- [x] **Simulation Data Collection & Augmentation** — [Collect demonstrations and export LeRobot v3 datasets](collection/README.md)
- [x] **Behavior Cloning Training & Inference** — [Train and run π₀.₅ policies for Franka and Unitree G1D](training/README.md)
- [x] **Evaluation Benchmark & Metrics** — [Evaluate policies and rescore trajectories](benchmark/README.md)
- [x] **Agent Harness** — [Run a planner with a low-level policy](harness/README.md)
- [ ] **Reinforcement Learning Training Code**

## 🚀 Run Your First Evaluation

Install the [shared simulator and kitchen assets](collection/deploy/README.md) on Linux with Python 3.11. Open two terminals at the repository root and run `source collection/.venv/bin/activate` in each.

In the first terminal, start the stationary diagnostic policy.

```sh
python -m benchmark.scripts.check_policy --port 5595
```

In the second terminal, run two control steps on the first `agent40` case.

```sh
pamm-eval --suite agent40 --limit 1 --steps 2 \
  --policy-url http://127.0.0.1:5595 --out runs/first --export
```

Check `runs/first/summary.json` for the result. The case directory contains the trajectory and scoring report. See the [benchmark guide](benchmark/README.md#evaluate-a-policy) for full-length evaluations on `agent40` and `seen161`.

## 🤖 Run PAMM with PhyAgentOS

The [PhyAgentOS](https://github.com/PhyAgentOS/PhyAgentOS-core) agent uses the `pamm` Skill to orchestrate Franka π₀.₅ evaluations in RoboCasa. Describe the policy, tasks and metrics in natural language.

> Use the `pamm` Skill to evaluate the mixed π₀.₅ policy (`pi05`) on all 40 requests in `agent40` with each task’s official step budget. For each preference (F, C, G, S), report the number of requests scored, success rate (SR) and preference compliance (PC). Share the path to `summary.json`.

<details>
<summary>Set up the evaluation workspace and install the <code>pamm</code> Skill</summary>

Start at the PAMM repository root on Linux x86-64 with Python 3.11, CUDA, EGL, FFmpeg, GitHub CLI and Hugging Face CLI. Prepare the [simulator and kitchen assets](collection/deploy/README.md) and the [OpenPI environment](training/README.md#environment). The Skill requires 18,000 MiB of free GPU memory. The five checkpoints occupy about 62 GB.

Run these commands in a fresh shell to prepare the simulator and policy runtimes, verify the checkpoints and install PhyAgentOS, the `pamm` Skill and its nodes.

```bash
export BP_SIM_ENV="$PWD/collection/.venv"
export BP_POLICY_ENV="$PWD/training/vendor/openpi/.venv"
export BP_ROOT="$(realpath ../pamm-phyagentos)"
export BP_SIM_ROOT="$BP_ROOT/simulator"
export BP_MODEL_ROOT="$BP_ROOT/checkpoints"
mkdir -p "$BP_SIM_ROOT"
ln -s "$PWD/collection/.deps" "$BP_SIM_ROOT/deps"
cd "$BP_ROOT"
gh repo clone sxshco/benchmark-pamm
git -C benchmark-pamm checkout --detach 698093172ac76f7ac0ba28ade0a19d36b8f23b2d
hf download pamm-project/pamm-franka-simulation-pi0.5 \
  --revision 4d88ea0e3788a59189350130781f6d24d7cb17a8 \
  --local-dir "$BP_MODEL_ROOT"
bash benchmark-pamm/scripts/bootstrap.sh
source environments/activate.sh
paos onboard
```

In the same shell, [connect a model provider](https://github.com/PhyAgentOS/PhyAgentOS-core#2-connect-a-model) for the agent. Run `paos skill inspect pamm` to view the installed profiles.

For an existing PhyAgentOS workspace with the PAMM simulator and checkpoints configured, install the Skill from the registry with `paos skill install pamm`.

</details>

From the evaluation workspace, start the Skill runtime for the mixed policy and open a conversation with the agent.

```bash
source environments/activate.sh
paos skill start pamm --profile pi05
paos agent
```

Send the request above. The agent starts a `pamm.policy` session and waits for it to reach `running`. It reads the task IDs from `pamm.benchmark.describe`, passes them to `pamm.benchmark.run` and monitors progress. Once the run finishes, the agent reads `summary.json`, reports the scores and closes the policy session. The same directory contains per-request scores in `metrics.csv`.

To select a subset, give the agent the zero-based task IDs. For all four preferences across 161 kitchen layouts, ask it to run `seen161`. For a preference-specific policy, set `--profile` to `pi05_f`, `pi05_c`, `pi05_g` or `pi05_s` and ask for the matching requests.

After the conversation, run `paos skill stop pamm` to release the runtime.

## 📦 Datasets & Models

Find datasets and checkpoints on [Hugging Face](https://huggingface.co/pamm-project). Each repository card describes the data schema or checkpoint and includes usage examples.

| Artifact | Platform & Scope | Format & Details | License | Status |
| :--- | :--- | :--- | :---: | :---: |
| [`pamm-franka-simulation`](https://huggingface.co/datasets/pamm-project/pamm-franka-simulation) | RoboCasa Franka · `2,284` demos (`491` orig + `1,793` aug) | LeRobot v3.0 (`11.48M` frames, `20 Hz`, `F`/`C`/`G`/`S`) | MIT | ✅ Released |
| [`pamm-franka-simulation-pi0.5`](https://huggingface.co/pamm-project/pamm-franka-simulation-pi0.5) | RoboCasa Sim `π₀.₅` · `5` policies (`F`/`C`/`G`/`S`/`MIX`) | OpenPI Orbax (`step 29999`, `20`-dim → `(10, 12)`) | Gemma | ✅ Released |
| [`pamm-g1d-realworld`](https://huggingface.co/datasets/pamm-project/pamm-g1d-realworld) | Unitree G1D · `402` VR-teleoperated demos (`~10.1 h`) | LeRobot v3.0 (`1.09M` frames, `30 Hz`, `3` cams, `F`/`C`/`G`/`S`) | MIT | ✅ Released |
| [`RealRobot_G1D_Evaluation`](https://huggingface.co/datasets/pamm-project/RealRobot_G1D_Evaluation) | Unitree G1D · `80` trials across `5` layouts, `4` preferences and `2` modes | `240` FPV + `80` TPV MP4s + `artifacts.tar` JSONL logs | MIT | ✅ Released |
| [`pamm-g1d-realworld-pi0.5`](https://huggingface.co/pamm-project/pamm-g1d-realworld-pi0.5) | Unitree G1D Real `π₀.₅` · `4` policies (`F`/`C`/`G`/`S`) | OpenPI Orbax (`step 29999`, `11`-dim → `(30, 10)`) | Gemma | ✅ Released |

## 📊 Main Results

We decouple task competence (**`SR`** full-task success, **`ISR`/`CSR`** independent/prerequisite subgoal return) from process alignment (**`PC`** trajectory compliance, **`PS`** terminal satisfaction; **`Col↓`** collisions/trial). Explore live `PAMM-Score` rankings and all-12-metric diagnostics on the [**PAMM Leaderboard**](https://huggingface.co/spaces/pamm-project/leaderboard), or view interactive charts on the [Project Page](https://hcplab-sysu.github.io/PAMM/#results).

**RoboCasa Simulation (`234/40` test tasks, Paper Table 1 — `SR / ISR / PC` in `% ↑`):**

| Paradigm & Method | Functional | Categorical | Greedy | Safety |
| :--- | :---: | :---: | :---: | :---: |
| *(a) Imitation Learning* — `π₀.₅` | **1.87** / **29.53** / **34.44** | **3.31** / **26.71** / **30.93** | **7.69** / **42.09** / 12.51 | **8.27** / **35.66** / **66.47** |
| *(a) Imitation Learning* — `GR00T N1.5` | 0.00 / 11.90 / 29.12 | 0.00 / 6.43 / 23.70 | 0.00 / 8.32 / **41.67** | 0.00 / 16.00 / 62.45 |
| *(a) Imitation Learning* — `SmolVLA` | 0.00 / 4.02 / 27.67 | 0.00 / 4.66 / 19.60 | 0.00 / 7.29 / 3.15 | 0.00 / 11.02 / 49.54 |
| *(a) Imitation Learning* — `Light-WAM` | 0.00 / 0.65 / 26.19 | 0.00 / 0.74 / 22.15 | 0.00 / 0.62 / 17.60 | 0.00 / 0.77 / 46.12 |
| *(a) Imitation Learning* — `GR00T N1.7` | 0.00 / 0.00 / 27.45 | 0.00 / 0.00 / 17.68 | 0.00 / 0.00 / 3.76 | 0.00 / 0.00 / 52.67 |
| *(b) Process RL* — `π₀.₅/M` *(mixed baseline)* | 1.87 / 26.81 / 23.68 | 0.00 / 24.49 / 35.22 | 0.00 / 25.00 / 4.78 | 0.00 / 19.44 / 8.62 |
| *(b) Process RL* — **`π₀.₅/RL`** *(Flow-SDE PPO)* | **11.11** / **52.04** / **38.30** | **5.88** / **52.35** / **42.91** | **10.00** / **48.33** / 4.41 | **10.00** / **56.50** / **76.04** |
| *(b) Process RL* — `SmolVLA/RL` *(Residual PPO)* | 0.00 / 7.62 / 12.32 | 0.00 / 5.42 / 16.26 | 0.00 / 7.29 / **18.88** | 0.00 / 8.26 / 14.38 |
| *(c) Language Control* — `π₀.₅` + Harness | **5.56** / 22.04 / 2.71 | 0.00 / 17.27 / 6.05 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 2.43 |
| *(c) Language Control* — `π₀.₅/Astra` | **5.56** / 26.67 / 7.87 | 0.00 / 2.08 / 5.57 | 0.00 / 5.56 / 0.41 | 0.00 / 0.00 / 2.81 |
| *(c) Language Control* — `π₀.₅/Opus` | **5.56** / 27.78 / 6.13 | 0.00 / 1.52 / 3.73 | 0.00 / 2.78 / 0.20 | 0.00 / 0.00 / 2.66 |
| *(c) Language Control* — **`PyRUA-Lean/Astra`** | 0.00 / **43.43** / **45.69** | **9.09** / **46.52** / **52.65** | 0.00 / **18.61** / **1.05** | 0.00 / **24.67** / **35.69** |

**Unitree G1D Real Robot (`80` physical trials, Paper Table 8 — `Direct π₀.₅ / + Harness`):**

| Preference | SR↑ | ISR↑ | CSR↑ | PC↑ | PS↑ | Col↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Functional** | 0.00 / 0.00 | **6.50** / 2.50 | **1.43** / 0.63 | **16.59** / 10.67 | 45.00 / 45.00 | 1.00 / **0.60** |
| **Categorical** | 0.00 / 0.00 | **15.50** / 6.50 | **5.35** / 1.43 | **9.47** / 7.83 | 25.00 / **35.00** | **0.30** / 0.50 |
| **Greedy** | 0.00 / 0.00 | **25.50** / 8.50 | **25.50** / 8.50 | **10.06** / 3.31 | **24.50** / 8.50 | 0.90 / **0.20** |
| **Safety** | 0.00 / 0.00 | **4.50** / 0.00 | **4.50** / 0.00 | **21.54** / 12.15 | **57.50** / 50.00 | 0.10 / 0.10 |

## 📝 Citation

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

## 🙏 Acknowledgements

PAMM builds on [RoboCasa](https://robocasa.ai/), [OpenPI (`π₀.₅`)](https://github.com/Physical-Intelligence/openpi), [LeRobot](https://github.com/huggingface/lerobot), and the Unitree G1D platform. We thank the authors and maintainers of these open-source projects.

## ⚖️ License

See [LICENSE](LICENSE) for source licenses and [third-party notices](collection/THIRD_PARTY_NOTICES.md) for simulator dependencies and assets.

Released datasets ([`pamm-franka-simulation`](https://huggingface.co/datasets/pamm-project/pamm-franka-simulation), [`pamm-g1d-realworld`](https://huggingface.co/datasets/pamm-project/pamm-g1d-realworld), and [`RealRobot_G1D_Evaluation`](https://huggingface.co/datasets/pamm-project/RealRobot_G1D_Evaluation)) are licensed under the **MIT License**. Fine-tuned `π₀.₅` checkpoints are distributed under the upstream **Gemma Terms of Use**, and third-party simulator assets follow their respective licenses.
