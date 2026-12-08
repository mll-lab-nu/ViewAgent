# Setup: install, data, models, render services

Everything the other folders assume: the pinned software stack, the data and start models below the repo root, and
the render services IVP needs (P2V / V2P read pre-rendered images and need no service).

## 1. Install

```bash
git clone --recurse-submodules <this repo> && cd <repo>    # existing checkout: git submodule update --init --recursive
conda create -n viewagent python=3.12.14 -y && conda activate viewagent
pip install -r requirements/train_stack.lock.txt --extra-index-url https://download.pytorch.org/whl/cu130
bash scripts/install.sh                       # view_agent + VAGEN (editable), LLaMA-Factory submodule; writes .env
bash scripts/install_service.sh scannet       # the Habitat-Sim render env (conda env `habitat`); ai2thor / habitat_gs alike
```

The software stack (`requirements/README.md`): torch 2.11 cu130, SGLang 0.5.13 with attention backend fa3,
transformers 5.8.1, verl 0.9.0 (the `VAGEN/verl` submodule), ray 2.55.1, flash-attn 2.8.3. Every training run and
every self-served evaluation in examples/ used it, with every generation request at temperature 0, top_p 1,
repetition_penalty 1.0. Keys and per-machine settings go in `.env` (template `.env.example`): `VAGEN_PY` (python of the
stack), `HABITAT_PY` (render env), `WANDB_API_KEY` (optional), `OPENROUTER_API_KEY` / `OPENAI_API_KEY` (API models).

## 2. Data and models

```bash
bash scripts/download_all.sh scannet          # the released corpus with its views (data/scannet) + ScanNet meshes (data/viewagent_scannet/scans)
bash examples/setup/download_models.sh     # Qwen2.5-VL-7B-Instruct -> models/ (the default VGD_BASE_MODEL)
```

The released corpora are downloaded by `view_agent/envs/<corpus>/scripts/download_data.sh client` (`download_all.sh`
runs it); `examples/build_data_scannet`, `build_data_ai2thor` and `build_data_habitat_gs` rebuild them from scratch.
Default locations: `data/scannet` (`SCANNET_CORPUS`), `data/ai2thor` (`AI2THOR_CORPUS`), `data/habitat_gs`
(`HABITAT_GS_CORPUS`).

## 3. Render services (IVP only)

| corpus | start | default URL the configs use |
|---|---|---|
| ScanNet (Habitat-Sim) | `bash examples/setup/start_render_service_scannet.sh` (one instance on 8 GPUs, ~10 GB each; `GPUS=`, `WORKERS=`), or `bash view_agent/envs/scannet/scripts/launch_service.sh <workers> <gpus> 1 <port> 86400` | `client_url.txt` (one line, `;`-separated for several services), `VGD_CLIENT_URL`, `RENDER_URL` |
| AI2-THOR (CloudRendering, CPU lavapipe) | `SCENES=<file> PORT=8823 bash examples/setup/start_render_service_ai2thor.sh` (+ `warm_scenes_ai2thor.sh`) | `VGD_CLIENT_URL` (training, 8823), `AI2THOR_RENDER_URL` (evaluation) |
| Habitat-GS (gsplat, CUDA only) | one process per GPU: `CUDA_VISIBLE_DEVICES=<gpu> $SPLAT_PY -m view_agent.envs.habitat_gs._common.service.splat_service --gs_root=$HABITAT_GS_ROOT --port=8814 --warm_scenes=<scenes> --mem_budget_gb=4` (several: `;`-separated URLs + `RENDER_ROUTE_POLICY=scene_hash`; `view_agent/envs/habitat_gs/README.md`) | `VGD_CLIENT_URL` (8814), `HABITAT_GS_RENDER_URL` |

`launch_services.sh` / `stop_services.sh` start and stop all three for the nine-task evaluation suite
(`examples/eval_zero_shot/suite`). A self-signed HTTPS service needs `RENDER_TLS_NO_VERIFY=1` in the client.

AI2-THOR runs on Mesa's CPU Vulkan driver (lavapipe: `AI2THOR_RENDER_BACKEND=lavapipe`, `AI2THOR_LVP_ICD=<icd json>`),
so it opens no GPU graphics context. On some machines a graphics context on a GPU that also runs CUDA work hangs the
card or returns corrupted frames; keep graphics (Habitat-Sim EGL, Unity Vulkan) off the training GPUs if you see that.

## 4. Check before a run

```bash
bash examples/setup/check.sh               # the stack against requirements/ (STACK_CHECK_STRICT=1: fail on a mismatch)
RENDER=1 bash examples/setup/check.sh      # + re-render 12 stored ScanNet views through client_url.txt, pixel-compared
```

`check_render_service.sh` is the render check alone (`render_check_views.json` names the 12 fixture views; `--jsonl
<file> --n N` checks rows of a corpus instead).

## Files

| file | what |
|---|---|
| `download_models.sh` | the base model into `models/`; `released` adds the released ViewAgent checkpoints |
| `check.sh` | stack check (+ render check) |
| `start_render_service_scannet.sh`, `check_render_service.sh`, `render_check_views.json` | ScanNet render service on one box and its pixel check |
| `start_render_service_ai2thor.sh`, `warm_scenes_ai2thor.sh` | AI2-THOR render service (256 px, lavapipe) |
| `launch_services.sh`, `stop_services.sh` | all three services for the evaluation suite (`python -m view_agent.eval.services`) |
