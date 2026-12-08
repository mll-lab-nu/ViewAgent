# Setting up a training box (View Graph Distillation: RL + SFT + evaluation)

A new GPU machine to a verified training run in one pass. Every "why" below is a failure that happened on a real box.
Cluster-specific wrappers and machine facts (roots, quotas, logins) are not part of this repository.

## 0. What the box needs

| | minimum | why |
|---|---|---|
| GPU | 8x 80 GB (H100) or larger (H200) for the 7B training runs (`examples/scannet_*`, `ai2thor_main_method`, `habitat_gs_main_method`) | FSDP actor + critic and SGLang share the cards (rollout memory 0.4 of the free memory; 0.35 on 80 GB cards) |
| host RAM | **>= 700 GB** (measured on an 8B PPO run) | a 256 GB job crashed 3x at the first actor update (4 GPUs); actor/critic params + Adam are offloaded to host RAM |
| driver | >= 580 (CUDA 13; torch 2.11 cu130) | 610.43.02 is verified (two clusters) |
| disk | ~1 TB free on ONE fast volume | one full PPO checkpoint (actor + critic + optimizer) is a few hundred GB, transient 2x while saving, + best HF weights; env ~60 GB, data ~10 GB |
| network | pip, conda, Hugging Face | models / data / kernels come from the Hub |

Workspace layout on every server: `<root>/projects/viewagent_all/{miniconda3, cuda13, <this repo>}`; `<root>` is the
big volume (never a small home). Local NVMe / "local SSD" roots are fast but EPHEMERAL: copy final weights to
persistent storage right after a run.

## 1. System (root) -- only if the image has no driver

Debian/Ubuntu: NVIDIA's CUDA apt repo (`developer.download.nvidia.com/compute/cuda/repos/<distro>/x86_64/cuda-keyring_1.1-1_all.deb`,
`debian13` exists), then `linux-headers-$(uname -r) nvidia-open` (+ `cuda-drivers-fabricmanager-<branch>` on NVSwitch boxes;
`nvidia-smi --query-gpu=fabric.state` must say Completed) and `libegl1 libgl1 libgles2 libopengl0 libglvnd0 ninja-build rsync`
(EGL for the ScanNet renderer). Several empty local NVMe disks -> one RAID0 (`mdadm --level=0`) mounted as `<root>`.
Do NOT install a system CUDA toolkit on a small root disk -- step 2 brings one.

## 2. Environments

```bash
# conda in <root>/projects/viewagent_all/miniconda3, then:
conda create -y -n viewagent python=3.12 && conda activate viewagent
bash scripts/install.sh                     # view_agent + VAGEN editable; LLaMA-Factory submodule (SFT runs it from source)
bash scripts/install_train_stack.sh         # RL stack; idempotent -- rerun after any failure, it resumes
bash scripts/install_service.sh scannet     # render service env (habitat), only on the render host
```

`install_train_stack.sh` does what `VAGEN/scripts/install.sh` alone does not (each was a crash):

1. **nvcc**: `causal-conv1d` builds from source (`NameError: bare_metal_version` = no nvcc); sglang's `deep_gemm` asserts
   `CUDA_HOME` at runtime. No system toolkit -> conda `nvidia/label/cuda-13.0.2 cuda-toolkit` into `CUDA_PREFIX`, plus the
   `lib64 -> targets/x86_64-linux/lib` link and `CPATH`/`LIBRARY_PATH` (`cuda_runtime_api.h: No such file` otherwise).
2. **extras**: `codetiming`, `cachetools==7.2.0`, `trl==0.9.6 --no-deps` (verl imports them; the locks miss them), `pytest-asyncio`.
3. **flash-attn 2 as a local package**. VAGEN deliberately installs none (no wheel past torch 2.9) and lets transformers fetch
   `kernels-community/flash-attn2` from the Hub. That fetch runs a publisher-trust API call on EVERY model load: it fails with
   `HF_HUB_OFFLINE=1`, and with `429 Too Many Requests` when several workers load at once or the token was just used for big
   downloads (anonymous calls still pass -- the limit is per token). Symptom: `ImportError: FlashAttention2 has been toggled on
   ... doesn't seem to be installed` after `could not verify publisher trust status`. The script builds 2.8.3 for the GPU's
   arch (~30 min, MAX_JOBS <= 64) or installs `FLASH_ATTN_WHEEL`. Save the wheel for the next box
   (`pip wheel --no-deps --no-build-isolation flash-attn==2.8.3 -w data/wheels`; torch 2.11 / cu130 / same arch only).
   Blackwell (sm120): no FA2 build -- keep the Hub path working (network on, token not throttled).
4. **`.env`**: `CUDA_HOME` and `LD_LIBRARY_PATH=<site-packages>/nvidia/cu13/lib` (torch's own runtime). `sgl_kernel` preloads
   `libcudart` from `CUDA_HOME`; without the loader path the SGLang scheduler subprocess dies with
   `libcudart.so.13: cannot open shared object file` -> `Rank 0 scheduler died during initialization (exit code: 127)`.
   Cluster modules (`module load cuda`) set this for you; conda toolkits do not.
5. prints `RLCHECK ok ray 2.55.1 sglang 0.5.13 torch 2.11.0+cu130 transformers 5.8.1 | flash_attn 2.8.3 | gpus N`.

Harmless noise: `libnuma.so: cannot open shared object` (NUMA pinning skipped), `habitat-sim requires imageio-ffmpeg`,
`python-dotenv could not parse statement`, `torchtitan/veomni/megatron engine is not available`.

## 3. `.env` (copy from the machine you came from; only `.sh` files read it)

Required for training: `VIEWAGENT_ROOT`, `VAGEN_PY`, `VIEWAGENT_PY`, `VGD_BASE_MODEL` (default
`models/Qwen2.5-VL-7B-Instruct`), `RENDER_SERVICE_TOKEN` (the render client sends it; a missing token =
`401 Unauthorized` on every render), `CUDA_HOME`, `LD_LIBRARY_PATH` (both written by step 2), `HABITAT_PY` on the render
host; `HF_TOKEN` for gated downloads, `WANDB_API_KEY` for W&B logging (optional). Never print or commit it.

## 4. Data, model, render service

```bash
bash view_agent/envs/scannet/scripts/download_data.sh service    # meshes for the renderer (~32 GB, 286 scenes)
bash examples/setup/download_models.sh                       # Qwen2.5-VL-7B-Instruct -> models/
GPUS=0,1,2,3 WORKERS=40 bash examples/setup/start_render_service_scannet.sh     # 10 workers/GPU, ~10 GB each
echo http://127.0.0.1:10100 > client_url.txt; bash examples/setup/check_render_service.sh
```

The training corpus is downloaded by `view_agent/envs/scannet/scripts/download_data.sh client` (-> `data/scannet`,
the default of the VGD configs); `examples/build_data_scannet` rebuilds it from scratch (its README lists the inputs). Download the scans and the model in parallel with step 2 (they don't
depend on it). On a shared renderer write its URL into
`client_url.txt` (`start_render_service_scannet.sh` writes `127.0.0.1`, which is wrong for clients on other nodes).

## 5. Verify before any real run (in this order)

1. `RLCHECK ok` (step 2) and `RENDER CHECK OK` (step 4).
2. `bash examples/setup/check.sh`: the installed stack against `requirements/` (`STACK_CHECK_STRICT=1` makes a
   mismatch fatal; `RENDER=1` adds the render check).
3. `bash examples/scannet_main_method/run.sh --dry-run`: the resolved config and every stage command; nothing runs.
4. `SMOKE=1 bash examples/scannet_main_method/run.sh`: one round at minimum size (2 RL steps, 1 SFT epoch, then the
   final RL for 2 steps) under the run name `<name>_smoke` -- RL, graph, SFT data, SFT and the final RL end to end.
5. Only then the real run (`bash examples/scannet_main_method/run.sh`; README in `examples/scannet_main_method/`).

If a step hangs with the GPUs at 0 %: `py-spy dump --pid <TaskRunnerV1 pid>` (py-spy comes with step 2). Known past hang:
the wandb validation-episode table rendered all 860 validation episodes before choosing 32 (fixed in VAGEN b5bbba8).

## 6. Things that bite

- Checkpoints are world-size bound: changing the GPU count needs a fresh `verl_checkpoints` (rename the old one; never
  delete).
- Rerunning the same command resumes after the last finished stage (an RL stage from its latest verl checkpoint):
  rename a failed run's dir before a clean restart.
- VAGEN's eval config loader treats every env-config key containing `dir` or `path` as a file path and makes its value
  absolute (`direction_hint: exact` became `/.../configs/exact`): never put `dir`/`path` in a non-path option name.
- `pkill`/`pgrep -f` patterns match their own ssh command line: stop runs by PID (`ps` + `kill <pid>`, then `ray stop --force`).
