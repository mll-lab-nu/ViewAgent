<h1 align="center">
  <img src="assets/viewsuite_logo.png" alt="ViewSuite logo" height="34" style="vertical-align: middle; margin-right: 6px;">
  Planning with the Views
</h1>

<!-- Badges -->
<div align="center">

[![Paper](https://img.shields.io/badge/📄-Paper-b31b1b.svg)](https://arxiv.org/abs/2605.29563)
[![Homepage](https://img.shields.io/badge/🏠-Homepage-blue.svg)](https://viewagent.github.io/)
[![Models](https://img.shields.io/badge/🤗-Models-yellow.svg)](https://huggingface.co/collections/MLL-Lab/viewagent-models)
[![Data](https://img.shields.io/badge/🤗-Data-orange.svg)](https://huggingface.co/collections/MLL-Lab/viewagent-datasets)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

<p align="center">
  <a href="https://openreview.net/profile?id=~Kangrui_Wang2">Kangrui Wang</a><sup>1</sup>,
  <a href="https://scholar.google.com/citations?user=WR875gYAAAAJ&hl=en">Linjie Li</a><sup>2</sup>,
  <a href="https://zyang-ur.github.io/">Zhengyuan Yang</a><sup>3</sup>,
  <a href="https://github.com/shiqichen17">Shiqi Chen</a><sup>4</sup>,
  <a href="https://zihanwang314.github.io/">Zihan Wang</a><sup>1</sup>,
  <a href="https://profiles.stanford.edu/fei-fei-li">Li Fei-Fei</a><sup>5</sup>,
  <a href="https://jiajunwu.com/">Jiajun Wu</a><sup>5</sup>,
  <a href="https://geometry.stanford.edu/member/guibas/">Leonidas Guibas</a><sup>5</sup>,
  <a href="https://www.microsoft.com/en-us/research/people/lijuanw/">Lijuan Wang</a><sup>3</sup>,
  <a href="https://limanling.github.io/">Manling Li</a><sup>1</sup>
</p>
<p align="center">
  <sup>1</sup>Northwestern University&nbsp;&nbsp;
  <sup>2</sup>University of Washington&nbsp;&nbsp;
  <sup>3</sup>Microsoft&nbsp;&nbsp;
  <sup>4</sup>University of Oxford&nbsp;&nbsp;
  <sup>5</sup>Stanford University
</p>

<p align="center">
  <img src="assets/environment_overview.png" alt="ViewSuite environment overview" width="90%">
</p>

---

## 📢 Updates

- **[2026-05-20]** We release the ViewSuite codebase, benchmark, and the iterative self-exploration training framework, along with the [dataset](https://huggingface.co/datasets/MLL-Lab/viewsuite) and [trained checkpoints](https://huggingface.co/collections/MLL-Lab/viewagent-models) on HuggingFace.
- **[2026-05-28]** Paper on [arXiv](https://arxiv.org/abs/2605.29563).
- **[2026-12-08]** New code release for the updated experiments (Habitat-Sim renders, horizontal-plane action space), with the
  [checkpoints](https://huggingface.co/collections/MLL-Lab/viewagent-models) and
  [corpora and trajectories](https://huggingface.co/collections/MLL-Lab/viewagent-datasets) of section 7. The table
  numbers cited below refer to the updated version of the paper. The first release (code and data) is kept: see
  the First release section below.

## 🌟 Overview

Can VLMs predict how each camera move changes the view, and plan many such moves ahead? We call this ability **view planning**: using camera moves as planning primitives to find a target view in 3D. It factors into two coupled abilities: (1) **tracking** how given camera actions change the view, and (2) **composing** them into a multi-turn plan that localizes an unseen target view.

**ViewSuite** is a 3D point-cloud environment and benchmark suite for view planning with full 6-DoF camera pose control, built on 286 real [ScanNet](http://www.scan-net.org/) indoor scenes (~55K view pairs, ~165K task instances). It probes view planning through three diagnostic tasks:

- **Path-to-View (P2V)**: predict the resulting view from an action sequence *(single-turn, tests tracking)*.
- **View-to-Path (V2P)**: infer the action sequence between two views *(single-turn, tests tracking)*.
- **Interactive View Planning (IVP)**: plan view changes over multiple turns and submit a 6-DoF camera pose estimate of the target view *(multi-turn, tests planning)*.

Across 13 frontier VLMs, a sharp **planning gap** emerges: the best models exceed 70% on short-horizon P2V/V2P but reach at most **21.3%** on IVP (Gemini 3.1 Pro; GPT-5.4 Pro reaches 19.9%), and over 90% of their successes occur only after the target view becomes observable. To close this gap, we train a multi-turn **VLM agent** with an **iterative framework** that alternates *self-exploration* (reinforcement learning in ViewSuite) with *view graph distillation*. Every trajectory, successful or not, traces valid view transitions; aggregated across exploration they form a **view graph**, an empirical **world model** of view transitions, and distilling sampled paths into supervised demonstrations is a form of **on-policy distillation** with no teacher stronger than the environment. This lifts Qwen2.5-VL-7B from **2.5% → 47.8%** on Interactive View Planning, surpassing every frontier model evaluated.

View planning is a form of **active perception**: the agent actively chooses where to look next instead of passively consuming pre-recorded views. ViewSuite scores 6-DoF camera pose localization rather than physical arrival, which isolates viewpoint reasoning, a capability **embodied agents** also need, from physical navigation. The trained **multi-turn VLM agents** are released as the [ViewAgent checkpoints](https://huggingface.co/collections/MLL-Lab/viewagent-models) on HuggingFace.

For more details, see the [paper on arXiv](https://arxiv.org/abs/2605.29563), the [project homepage](https://viewagent.github.io/), and the [TL;DR thread on X](https://x.com/ManlingLi_/status/2067697152722415623).

## 📦 Repository Structure

```
ViewAgent/
├── view_agent/            # Python package
│   ├── envs/              # ScanNet / AI2-THOR / Habitat-GS: P2V, V2P, IVP + render services
│   ├── harness/           # ivp_history harness (structured IVP protocol, GRAIL training)
│   ├── eval/              # evaluation suite on top of VAGEN's evaluation runner
│   └── train/graphrl/     # GraphRL: RL (verl) + SFT data generation (sft_gen) + collection;
│                          #   vgd/: View Graph Distillation controller and configs (section 7)
├── VAGEN/                 # submodule, pinned to VAGEN main (verl + harnesses + evaluation)
├── LLaMA-Factory/         # submodule, SFT trainer
├── examples/              # one folder per experiment: README + run.sh (index: examples/README.md)
│   ├── setup/             # install, software stack, models, render services, checks
│   ├── build_data_*/      # the corpora: ScanNet, AI2-THOR, Habitat-GS
│   ├── eval_zero_shot/    # API / open-weight zero-shot evaluation; suite/ = the nine-task evaluation suite
│   ├── eval_checkpoint/   # any checkpoint -> paper-format table
│   ├── scannet_main_method/   # main method (Qwen2.5-VL-7B, InternVL3-8B)
│   ├── ai2thor_main_method/, habitat_gs_main_method/
│   └── downstream_grpo/   # Table 7
├── requirements/          # the training / evaluation software stack (lock file + notes)
├── scripts/               # install, download, checks
└── docs/                  # TRAINING_SETUP.md
```

All commands run from the repo root; `VIEWAGENT_ROOT` is that root (written to `.env` by the
install scripts). Keys and per-machine settings live in `.env` (template `.env.example`).

### IVP protocols

| env (per corpus) | interface | harness | used by |
|---|---|---|---|
| `ScanNetIVP`, `Ai2ThorIVP`, `HabitatGSIVP` (default) | ViewAgent / paper-era: system prompt of the released transcripts, `<think>..</think><action>..</action>` (think optional; `format: action_legacy` or `eval_mode`), `answer(tx,ty,tz,rx,ry,rz)` | `concat` | evaluation, the released checkpoints |
| `*IVPStructured` | self-contained observation per turn, `<answer>` / `graphrl` / `grail` formats, `submit(...)`, `max_actions_per_turn` | `ivp_history` | the GRAIL training recipe and its collect configs |

Both run on the same camera: the default action space, no roll (`view_agent/envs/ACTION_SPACE.md`).

---

## ⚙️ 1. Installation

```bash
git clone --recurse-submodules https://github.com/mll-lab-nu/ViewAgent.git
cd ViewAgent                  # existing checkout: git submodule update --init --recursive

conda create -n viewagent python=3.12 -y && conda activate viewagent
bash scripts/install.sh                     # view_agent + VAGEN (editable), LLaMA-Factory submodule; writes .env
bash scripts/install_service.sh scannet     # render env for IVP (conda env `habitat`); or ai2thor / habitat_gs
bash scripts/install_train_stack.sh         # training box only: torch/verl/sglang stack, ends with RLCHECK ok
```

A new training box end to end: [`docs/TRAINING_SETUP.md`](docs/TRAINING_SETUP.md).

## 📥 2. Data and Checkpoints

**What this repository contains:** code, configs and the scripts that build every corpus. The checkpoints and corpora
of the experiments in section 7 are released on Hugging Face ([released checkpoints and data](#released-checkpoints-and-data));
the download scripts below fetch them. To rebuild a corpus instead, obtain each input from its original source, under
that source's terms, and run the script listed below; the `examples/build_data_*` READMEs give the steps, hardware and
expected statistics.

| data | used by | where to obtain it | script |
|---|---|---|---|
| ScanNet v2 scans (`<scene>_vh_clean.ply`, 286 scenes) | ScanNet render service, ScanNet corpus | [ScanNet](http://www.scan-net.org/), after agreeing to the ScanNet Terms of Use; the paper's dataset [`MLL-Lab/viewsuite`](https://huggingface.co/datasets/MLL-Lab/viewsuite) (gated, under ScanNet's terms) packages the meshes the render service reads | `view_agent/envs/scannet/scripts/download_data.sh service` (from the paper's dataset) |
| ViewSuite-15K, Open3D renders (the paper's released cameras and views) | input of the ScanNet corpus | the first release's dataset `MLL-Lab/viewsuite` (gated), archive `viewagent15k_scannet_open3d.tar.gz` at revision `03424a0a` (command below) | `view_agent.utils.download_targz_hf` (command below) |
| ScanNet corpus (P2V / V2P / IVP, 256 x 256 Habitat-Sim renders) | `eval_*`, `scannet_main_method`, `downstream_grpo` | built from the two inputs above | `examples/build_data_scannet/run.sh` |
| AI2-THOR corpus | `ai2thor_main_method`, `eval_zero_shot` | built from the 120 iTHOR scenes of the `ai2thor` 5.0 package ([AI2-THOR](https://github.com/allenai/ai2thor), Apache-2.0) | `examples/build_data_ai2thor/run.sh` |
| Habitat-GS scenes (129, 3D Gaussian Splatting) | Habitat-GS render service, Habitat-GS corpus | the GS dataset of [Habitat-GS](https://github.com/zju3dv/habitat-gs): `scene01`-`scene65` are the Habitat-GS authors' own reconstructions; the 64 `interior_*` scenes are converted copies (with navmesh) of [InteriorGS](https://github.com/manycore-research/InteriorGS) scenes: read and accept the InteriorGS Terms of Use before you download or use them | `view_agent/envs/habitat_gs/scripts/download_data.sh service`; scene list with sources and file digests: `examples/build_data_habitat_gs/scenes.tsv` |
| Habitat-GS corpus | `habitat_gs_main_method`, `eval_zero_shot` | built from the scenes above | `examples/build_data_habitat_gs/run.sh` |
| MindCube | `downstream_grpo` | [`MLL-Lab/MindCube`](https://huggingface.co/datasets/MLL-Lab/MindCube) (its `data.zip`) | extracted to `data/mindcube`, see `examples/downstream_grpo/README.md` |
| models: Qwen2.5-VL-7B-Instruct (base), the zero-shot open-weight models | training; `eval_zero_shot` | their Hugging Face pages, under their own licenses | `examples/setup/download_models.sh`; `examples/eval_zero_shot/run_openweight.sh` (pinned revisions) |

The download scripts read the gated Hugging Face repos with your token (`hf auth login` or `HF_TOKEN`):

```bash
bash view_agent/envs/scannet/scripts/download_data.sh client      # ScanNet tasks with pre-rendered views (data/scannet)
bash view_agent/envs/scannet/scripts/download_data.sh service     # ScanNet meshes (data/viewagent_scannet/scans), for the IVP render service
bash view_agent/envs/ai2thor/scripts/download_data.sh client      # AI2-THOR tasks with views (data/ai2thor)
bash view_agent/envs/habitat_gs/scripts/download_data.sh client   # Habitat-GS tasks with pre-rendered views (data/habitat_gs)
bash scripts/download_checkpoints.sh                              # the four released checkpoints -> models/<name>/
```

`client` downloads a corpus with its pre-rendered views. The ScanNet and Habitat-GS views are renders of ScanNet and
InteriorGS scenes, so those two packages are gated under the ScanNet / InteriorGS terms: request access on their pages
first. Without access, `download_data.sh render` downloads the tasks (`MLL-Lab/ViewSuite-ScanNet` /
`MLL-Lab/ViewSuite-Habitat-GS`: text, cameras and per-image hashes) and re-renders every view locally from the meshes /
scenes (`service` first; ScanNet needs `HABITAT_PY`, Habitat-GS a CUDA GPU), checking each image against its stored
hash. The input of `build_data_scannet` comes from the first release:

```bash
python -m view_agent.utils.download_targz_hf --repo=MLL-Lab/viewsuite --revision=03424a0a66b6e98a62e2bc08dde597ae7dcaf5e1 \
  --files=viewagent15k_scannet_open3d.tar.gz --out=data            # ViewSuite-15K, Open3D renders (data/viewagent15k_scannet_open3d)
```

`bash scripts/download_all.sh <scannet|ai2thor|habitat_gs>` runs a corpus's `download_data.sh all`; for Habitat-GS,
accept the InteriorGS Terms of Use first (table above and [`examples/build_data_habitat_gs/README.md`](examples/build_data_habitat_gs/README.md)).

### Released checkpoints and data

Collections: [models](https://huggingface.co/collections/MLL-Lab/viewagent-models),
[data](https://huggingface.co/collections/MLL-Lab/viewagent-datasets). Each card gives the license and the terms of the
data it is derived from (table above).

| repository | contents | IVP All, test (section 7) |
|---|---|---|
| [`MLL-Lab/VGD-Qwen2.5-VL-7B-ScanNet`](https://huggingface.co/MLL-Lab/VGD-Qwen2.5-VL-7B-ScanNet) | ScanNet main method, Qwen2.5-VL-7B-Instruct | 55.8 |
| [`MLL-Lab/VGD-InternVL3-8B-ScanNet`](https://huggingface.co/MLL-Lab/VGD-InternVL3-8B-ScanNet) | ScanNet main method, InternVL3-8B backbone | 67.2 |
| [`MLL-Lab/VGD-Qwen2.5-VL-7B-AI2-THOR`](https://huggingface.co/MLL-Lab/VGD-Qwen2.5-VL-7B-AI2-THOR) | AI2-THOR main method + final RL | 76.6 |
| [`MLL-Lab/VGD-Qwen2.5-VL-7B-Habitat-GS`](https://huggingface.co/MLL-Lab/VGD-Qwen2.5-VL-7B-Habitat-GS) | Habitat-GS main method | 66.4 |
| [`MLL-Lab/ViewSuite-ScanNet-Rendered`](https://huggingface.co/datasets/MLL-Lab/ViewSuite-ScanNet-Rendered) (gated) | the ScanNet corpus (P2V / V2P / IVP, every split) with its 256 x 256 Habitat-Sim views | - |
| [`MLL-Lab/ViewSuite-ScanNet`](https://huggingface.co/datasets/MLL-Lab/ViewSuite-ScanNet) | the same corpus as text and camera poses, without views (re-render script and per-image sha256 in the package) | - |
| [`MLL-Lab/ViewSuite-AI2-THOR`](https://huggingface.co/datasets/MLL-Lab/ViewSuite-AI2-THOR) | the AI2-THOR corpus, with its views | - |
| [`MLL-Lab/ViewSuite-Habitat-GS-Rendered`](https://huggingface.co/datasets/MLL-Lab/ViewSuite-Habitat-GS-Rendered) (gated) | the Habitat-GS corpus with its views | - |
| [`MLL-Lab/ViewSuite-Habitat-GS`](https://huggingface.co/datasets/MLL-Lab/ViewSuite-Habitat-GS) | the same corpus as text and camera poses, without views | - |
| [`MLL-Lab/ViewSuite-VGD-Trajectories`](https://huggingface.co/datasets/MLL-Lab/ViewSuite-VGD-Trajectories) | training trajectories of the ScanNet main method: the RL episodes of every round, view-graph snapshots, the distilled SFT data | - |
| [`MLL-Lab/ViewSuite-Eval-Trajectories`](https://huggingface.co/datasets/MLL-Lab/ViewSuite-Eval-Trajectories) | per-episode test logs of the section 7 evaluations | - |

Evaluate a released checkpoint: `bash examples/eval_checkpoint/run.sh models/VGD-Qwen2.5-VL-7B-ScanNet` (section 5).

## 🖥️ 3. Render Services (IVP only)

P2V and V2P read pre-rendered images from the jsonl. IVP renders on the fly through a per-corpus
HTTP service (Habitat-Sim for ScanNet), one resident scene per worker, pinned to explicit GPUs:

```bash
#                                                       MAX_WORKERS GPU_IDS OMP_CAP PORT RESTART
bash view_agent/envs/scannet/scripts/launch_service.sh  192         0,1,2,3 1       8767 86400
echo "http://<host>:8767" > client_url.txt     # training reads this file; several services: ';'-separated on one line
export RENDER_URL=http://<host>:8767            # evaluation configs read RENDER_URL (default http://127.0.0.1:10100)
```

The evaluation suite starts and stops the services itself (`services:` in the suite yaml).
Per-corpus details: `view_agent/envs/<corpus>/README.md`.

## 🎮 4. Try the Environments

```bash
python -m view_agent.envs.scannet.scannet_p2v.env                # answer A-D from the keyboard
python -m view_agent.envs.scannet.scannet_ivp.env --seed 0       # fly the camera (needs client_url.txt)
```

## 📊 5. Evaluation

VAGEN main has one backend, OpenRouter's request format. API models go to OpenRouter; your own
checkpoints are served with SGLang (or vLLM) and reached through `backends.openrouter.base_url`.

```bash
bash examples/eval_zero_shot/suite/run_suite.sh examples/eval_zero_shot/suite/configs/api_models.yaml                # API models, all nine tasks
bash examples/eval_zero_shot/suite/run_suite.sh examples/eval_zero_shot/suite/configs/local_models.yaml              # open-weight checkpoints, SGLang started by the suite
bash examples/eval_checkpoint/run.sh models/VGD-Qwen2.5-VL-7B-ScanNet [--corpus ...]                                # a released checkpoint (section 2): P2V, V2P, IVP
OPENAI_BASE_URL=http://127.0.0.1:8000/v1 \
  bash examples/eval_zero_shot/suite/models/openai_compatible.sh <served-name> scannet_ivp            # a server you already run (SGLang / vLLM)
```

Add `--limit 20` for a smoke test. Results: `exps/eval/<tag>/` per model and
`exps/eval/_suites/<suite>/comparison.md`. Details: [`examples/eval_zero_shot/suite/README.md`](examples/eval_zero_shot/suite/README.md),
[`view_agent/eval/README.md`](view_agent/eval/README.md).

## 🏋️ 6. Training

RL runs in verl through `python -m view_agent.train.graphrl.rl.main` (VAGEN's trainer with
`GraphRLTrainer` swapped in); SFT data comes from `view_agent/train/graphrl/sft_gen` and trains in
LLaMA-Factory. The experiments of section 7 run through the View Graph Distillation controller (section 7 and
[`examples/README.md`](examples/README.md)); machine setup for training: [`docs/TRAINING_SETUP.md`](docs/TRAINING_SETUP.md).

<p align="center">
  <img src="assets/iterative_training.png" alt="Iterative training pipeline (self-exploration + view graph distillation)" width="95%">
</p>

## 🔁 7. Experiments (256x256 Habitat-Sim renders, the default action space)

The paper's method and evaluation re-run in this repository's default setting: ScanNet scenes rendered with
Habitat-Sim at 256x256, the default action space without roll (`view_agent/envs/ACTION_SPACE.md`),
Qwen2.5-VL-7B-Instruct as the base model. Every experiment is
a folder of [`examples/`](examples/README.md) with a README (paper table, hardware and time, our result, exact steps)
and a `run.sh`.

- **Stack**: one pinned environment for every training run and self-served evaluation,
  [`requirements/`](requirements/README.md); check it with `python -m view_agent.utils.stack_check [--strict]`.
  Every request to a self-served model is greedy (temperature 0, top_p 1, repetition_penalty 1.0).
- **Data**: the corpora are rebuilt with the paper's recipe in the default setting (`examples/build_data_scannet`,
  `build_data_ai2thor`, `build_data_habitat_gs`).
- **Training** (View Graph Distillation, paper Algorithm 1: rounds of RL -> view graph -> SFT, then a final RL stage):
  `bash examples/scannet_main_method/run.sh` runs `python -m view_agent.train.graphrl.vgd.controller --config
  view_agent/train/graphrl/vgd/configs/scannet_main_method_local.yaml` on one node (`--dry-run` prints the stages); the other
  files in that directory are the ablations, baselines and other corpora (`*_local.yaml` run on one node). Model, data
  and output locations come from `VGD_BASE_MODEL`, `VGD_TRAIN_JSONL`, `VGD_DEV_JSONL`, `VGD_EXP_ROOT` (`.env.example`).
- **Evaluation** of a checkpoint (P2V, V2P, IVP; data parallel over one node's GPUs):
  `bash examples/eval_checkpoint/run.sh <hf model dir | experiment dir> [--corpus ...] [--split test|dev]`.

### Experiment index

Our numbers are single runs in the default setting, whose renderer, action space and multiple-choice options differ
from the paper's, so they test whether the paper's findings hold, not who scores higher. IVP = Interactive View Planning
success (%), Short / Long / All on the test split unless noted (ScanNet: 530 pairs, Short = view distance d < 3).

| experiment | paper | examples folder | ours | paper |
|---|---|---|---|---|
| Zero-shot, ScanNet: Gemini 3.1 Pro / GPT-5.1 / Qwen2.5-VL-7B (IVP All) | Table 2 | [`eval_zero_shot`](examples/eval_zero_shot/README.md) | 24.0 / 12.3 / 0.4 | 21.3 / 6.2 / 2.5 |
| Zero-shot, ScanNet: GLM-4.6V / Qwen3-VL-32B / Qwen2.5-VL-72B (IVP All) | Table 2 | `eval_zero_shot` | 2.5 / 1.3 / 0.4 | 4.0 / 1.5 / 1.1 |
| **Main method** (VGD, 3 rounds + final PPO) | Table 3 | [`scannet_main_method`](examples/scannet_main_method/README.md) | 66.3 / 50.1 / **55.8** | 66.8 / 37.3 / **47.7** |
| Main method, InternVL3-8B backbone (paper: a 400-step RL stage, Short / Long by path length) | Table 4, Table 25 | `scannet_main_method` (config `scannet_main_method_internvl3.yaml`) | 81.8 / 59.2 / 67.2 | 35.1 / 7.4 / 20.2 |
| AI2-THOR main method, 3 rounds, no final RL (S = GT <= 2 actions) | Table 31, Table 4 | [`ai2thor_main_method`](examples/ai2thor_main_method/README.md) | 78.6 / 54.0 / 56.7 | 73.7 / 58.9 / 61.1 |
| AI2-THOR main method + final RL (beyond the paper) | - | `ai2thor_main_method` | 85.7 / 75.4 / 76.6 | - |
| Zero-shot, AI2-THOR: Gemini 3.1 Pro / Qwen2.5-VL-7B / random (IVP All) | Table 31 | `eval_zero_shot` | 38.9 / 0.4 / 1.6 | 16.7 / 5.6 / 6.2 |
| Zero-shot, Habitat-GS: Gemini 3.1 Pro / Qwen2.5-VL-7B (IVP All) | Table 32 | `eval_zero_shot` | 23.0 / 0.0 | 16.7 / 0.5 |
| Habitat-GS main method (beyond the paper) | - | [`habitat_gs_main_method`](examples/habitat_gs_main_method/README.md) | 76.5 / 61.0 / 66.4 | - |
| Downstream GRPO, accuracy after training, Base -> Ours: P2V / V2P / MindCube | Table 7, Table 26 | [`downstream_grpo`](examples/downstream_grpo/README.md) | 43.9->51.9 / 39.7->50.5 / 62.7->71.5 | 45.1->57.3 / 44.8->52.8 / 56.3->66.2 |

Not part of this release: the ablations and training baselines of Table 3 (direct RL, success-only distillation,
1 / 2 rounds + RL, trajectory relabeling, random graph), the supervision types (Table 5, Table 22), the
rendering-shift and vision-only studies (Table 15, Table 33), the SFT -> RL baseline on ground-truth
demonstrations and the extensions with negative results (arrival supervision, AI2-THOR action-distance tasks):
this release has no example scripts or expected results for them.

Not re-run here: path construction and initialization (Table 24), rotation-snapping sensitivity (Table 13), the API
models' 3DGS columns (Table 11) and the remaining analysis tables; Table 2's other frontier models. The corpora are
built by `build_data_scannet` (App. A.3, Table 9), `build_data_ai2thor` (App. F.1) and `build_data_habitat_gs`
(App. F.2), and `eval_checkpoint` turns any checkpoint into the paper's table format.

---

## 🗂️ First release

The code of the first release (arXiv v1) is in this repository's history, one commit per day from 2026-05-21 to
2026-09-06 (`git log`). Its data is in the history of the gated dataset
[`MLL-Lab/viewsuite`](https://huggingface.co/datasets/MLL-Lab/viewsuite), whose main branch now holds only the ScanNet
meshes. Each code version and the dataset revision that has every archive it downloads:

| Code (commits) | `MLL-Lab/viewsuite` revision | Archives |
|---|---|---|
| 2026-05-21 to 2026-08-06 (`e943f0e` ... `07ffff7`) | `8a8eb52cc3df63ec8c3d7430b5dcf1bf011585a5` | `viewsuite_15k`, `viewsuite_15k_gs_test`, `scannet`, `mindcube` |
| 2026-08-12 to 2026-08-23 (`c4c2ec0` ... `3cbe244`) | `12a2edf5b7f0a543e13a06c9e0e7eae9b76dc734` | the above and `ai2thor` |
| 2026-09-06 (`8077547`) | `03424a0a66b6e98a62e2bc08dde597ae7dcaf5e1` | `viewagent15k_scannet_open3d`, `viewagent15k_scannet_gs_test`, `viewagent15k_ai2thor`, `viewagent_scannet`, `viewagent_mindcube` |

That code's download scripts read the dataset's main branch; pass the revision instead. The released task files are
the filtered splits the paper used (530 test pairs) under their plain names, while the training configs read
`data/viewsuite_15k/*_filter.jsonl`; link them. To train the first release's agent from `Qwen/Qwen2.5-VL-7B-Instruct`
(the two checkpoints of the first release, `MLL-Lab/viewagent-all-qwen25vl7b` and `-ivp-qwen25vl7b`, are no longer
hosted):

```bash
git checkout 8077547 && export VIEWSUITE_ROOT=$PWD           # install as that commit's README says
R=03424a0a66b6e98a62e2bc08dde597ae7dcaf5e1
python -m view_suite.utils.download_targz_hf --repo=MLL-Lab/viewsuite --revision=$R --out=data \
    --files=viewagent15k_scannet_open3d.tar.gz,viewagent15k_scannet_gs_test.tar.gz,viewagent_mindcube.tar.gz
python -m view_suite.utils.download_targz_hf --repo=MLL-Lab/viewsuite --revision=$R --out=data \
    --files=viewagent_scannet.tar.gz                                # meshes of the render service
ln -sfn viewagent15k_scannet_open3d data/viewsuite_15k
for f in data/viewagent15k_scannet_open3d/*.jsonl; do ln -sfn "$(basename "$f")" "${f%.jsonl}_filter.jsonl"; done
# start the render service (that README, section 3), then:
cp client_url.txt client_url_2.txt                              # the view-graph builder reads client_url_2.txt
cd GraphRL && bash examples/viewsuite/viewsuite_interactive_view_planning/run.sh
```

For the earlier commits use the revision of the table and the archive `viewsuite_15k.tar.gz` (it extracts to
`data/viewsuite_15k`, with the same task files); the `_filter` links are needed there too.

## 📝 Citation

If you find ViewSuite useful in your research, please consider citing our paper (also in [`CITATION.cff`](CITATION.cff)):

```bibtex
@misc{wang2026planningviews,
      title={Planning with the Views}, 
      author={Kangrui Wang and Linjie Li and Zhengyuan Yang and Shiqi Chen and Zihan Wang and Li Fei-Fei and Jiajun Wu and Leonidas Guibas and Lijuan Wang and Manling Li},
      year={2026},
      eprint={2605.29563},
      url={https://arxiv.org/abs/2605.29563}, 
}
```

## 🙏 Acknowledgements

ViewSuite is built on [ScanNet](http://www.scan-net.org/) for real 3D indoor scenes, and our training and evaluation framework draws on [VAGEN](https://github.com/mll-lab-nu/VAGEN), [verl](https://github.com/volcengine/verl), [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory), and [vLLM](https://github.com/vllm-project/vllm). We thank the authors of these projects for open-sourcing their work.

## 🤝 Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md) and our [Code of Conduct](CODE_OF_CONDUCT.md).

## 📄 License

The code in this repository is released under the [MIT License](LICENSE). The datasets and models listed in section 2
are subject to their own licenses and terms of use (those of ScanNet and InteriorGS among them).

Third-party code and its licenses: [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). The git submodules (`VAGEN`,
`LLaMA-Factory`, `view_agent/envs/habitat_gs/vendor/habitat-gs`) are recorded as commit pointers only and keep their
upstream licenses. `habitat-gs` is third-party code from
[zju3dv/habitat-gs](https://github.com/zju3dv/habitat-gs), and its license is determined by its upstream authors, not
by this project: at the commit pinned here its LICENSE file is the MIT License, and later upstream versions use the
Project Registration License v1.0. Check the upstream terms before you use it.
