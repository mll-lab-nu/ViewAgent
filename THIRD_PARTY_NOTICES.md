# Third-party notices

This repository's own code is under the MIT License ([`LICENSE`](LICENSE)). It contains no copied
third-party source files. The third-party software below is used through git submodules, which this repository
records as commit pointers only, or installed by the user from its own source; each keeps its own license.

## Git submodules

| path | upstream | pinned commit | license at the pinned commit |
|---|---|---|---|
| `VAGEN` | [mll-lab-nu/VAGEN](https://github.com/mll-lab-nu/VAGEN) | `41df5e7` | MIT (Copyright (c) 2025 RAGEN.AI) |
| `VAGEN/verl` (submodule of VAGEN) | a fork of [volcengine/verl](https://github.com/volcengine/verl), as recorded by VAGEN | `881ed248` | Apache-2.0 |
| `VAGEN/verl/recipe` (submodule of verl) | [verl-project/verl-recipe](https://github.com/verl-project/verl-recipe) | `e7f88957` | Apache-2.0 |
| `LLaMA-Factory` | a fork of [hiyouga/LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) with two data-processing changes (URL in `.gitmodules`) | `cd0fb9a2` | Apache-2.0 |
| `view_agent/envs/habitat_gs/vendor/habitat-gs` | [zju3dv/habitat-gs](https://github.com/zju3dv/habitat-gs) | `48676023` | MIT |

The license of `habitat-gs` is set by its upstream authors: later upstream versions (from `6df61863`) use the
Project Registration License v1.0, which requires companies and institutions to register before use. This
repository pins the MIT-licensed commit; check the upstream terms before you use it or move the pointer.

## Software installed separately

Not part of this repository and not redistributed by it; each is installed from its own source under its own
license. The pinned Python stack is listed in `requirements/train_stack.lock.txt`. Some components the examples ask
for:

| component | used by | license |
|---|---|---|
| [Habitat-Sim](https://aihabitat.org/) | the ScanNet render service, `build_data_scannet` | MIT |
| [AI2-THOR](https://github.com/allenai/ai2thor) | the AI2-THOR render service, `build_data_ai2thor` | Apache-2.0 |
| [gsplat](https://github.com/nerfstudio-project/gsplat) | the Habitat-GS renderer | Apache-2.0 |
| [SGLang](https://github.com/sgl-project/sglang), [vLLM](https://github.com/vllm-project/vllm) | serving models for evaluation and RL rollouts | Apache-2.0 |
| [PyTorch](https://github.com/pytorch/pytorch) | everything that trains or serves a model | BSD-3-Clause |
| [Transformers](https://github.com/huggingface/transformers) | models, processors | Apache-2.0 |

## Data and models

The datasets (ScanNet, the paper's ViewSuite data, AI2-THOR scenes, the Habitat-GS scenes including the InteriorGS
copies, MindCube) and the models (Qwen2.5-VL-7B-Instruct, InternVL3-8B, the zero-shot open-weight
models) are not distributed with this repository. Each is subject to its own license and terms of use; README.md,
section 2, lists where to obtain each one and under which terms.
