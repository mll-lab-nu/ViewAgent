# AI2-THOR

Synthetic rooms (120 iTHOR FloorPlans). World is Unity Y-up; the camera is a yaw / pitch /
roll controller (`_common/manipulator.py`) converted to OpenCV c2w for the shared task
code. Roll is available.

| task | class | registry name | needs render service |
|---|---|---|---|
| P2V | `ai2thor_p2v.env.Ai2ThorP2V` | `Ai2ThorP2V` | no |
| V2P | `ai2thor_v2p.env.Ai2ThorV2P` | `Ai2ThorV2P` | no |
| IVP | `ai2thor_ivp.env.Ai2ThorIVP` | `Ai2ThorIVP` -- ViewAgent interface, `concat` | yes |
| IVP (structured) | `ai2thor_ivp.env.Ai2ThorIVPStructured` | `Ai2ThorIVPStructured` -- `ivp_history` protocol | yes |

## Setup

```bash
export VIEWAGENT_ROOT=/path/to/ViewAgent
bash view_agent/envs/ai2thor/scripts/install_env.sh            # view_agent[service,ai2thor]; needs libvulkan1
bash view_agent/envs/ai2thor/scripts/download_data.sh client   # task jsonl + rendered views -> data/viewagent15k_ai2thor/
bash view_agent/envs/ai2thor/scripts/download_data.sh service  # warm the AI2-THOR scene cache (~/.ai2thor)
```

## Render service

Each worker owns one CloudRendering controller pinned to a GPU. The handler passes
`gpu_device=N` explicitly, so do not mask `CUDA_VISIBLE_DEVICES` around the launcher.

```bash
#                                                  MAX_WORKERS GPU_IDS OMP_CAP PORT RESTART
bash view_agent/envs/ai2thor/scripts/launch_service.sh 48      0,1,2,3 1       8765 86400
echo "http://<host>:8765" > $VIEWAGENT_ROOT/client_url_ai2thor.txt
```

The renderer converts OpenCV `(K, c2w)` into a Unity pose plus fov
(`_common/pose_utils.build_render_task`); intrinsics default to a 512x512, 90-degree
pinhole, which is what the data generator rendered with.

## Env config keys

Same keys as ScanNet (see its README) minus `render_backend` / `scannet_root`; plus
`render_width`, `render_height`, `render_fov` for the default intrinsics.

## Data processing

The corpus is built by the shared generator
`view_agent/envs/_common/data_processing/generate_view_pairs.py --corpus ai2thor`, which
constructs pairs the way the ScanNet corpus does: frames of a simulated capture walk,
greedy rotation-first plans, and MCQ distractors taken from other questions' plans.
`_common/data_processing/generate_data.py` is the AI2-THOR side of it (controller, walks
on the reachable grid, pose and image gates). `filter_low_semantic.py` is an optional VLM
pass over the result. Scenes are listed in `_common/scene_list.py`.

Poses are shown to the model and submitted in a Z-up frame (`geometry.Y_UP_TO_Z_UP`), as
in ScanNet; the rows and the renderer stay in Unity's Y-up world.

## Z-up setup (the corpus of `examples/build_data_ai2thor`)

This repository's AI2-THOR corpus and env use the ScanNet camera instead of the Y-up one above:
every camera is an OpenCV c2w in a right-handed **Z-up** world, `world = (x_u, z_u, y_u)` of
Unity's left-handed Y-up coordinates (`_common/zup.py`), so actions, snapping, pose readout and
the success test are ScanNet's default action space (0.5 m / 30 deg, no roll, pitch clamp +-60).

| task | class / registry name | needs render service |
|---|---|---|
| P2V / V2P | `Ai2ThorP2V` / `Ai2ThorV2P` (scene-agnostic MCQ envs) | no |
| IVP | `ai2thor_ivp.env.Ai2ThorZupIVP` / `Ai2ThorZupIVP` (`protocol: paper`) | yes |

**Rendering** (`_common/thor_backend.ThorRenderer`, shared by the generator, the validator and the
service): one AI2-THOR 5.0 CloudRendering controller per scene, one ThirdPartyCamera moved by
`UpdateThirdPartyCamera`, and the agent parked 50 m above the scene (its body is visible to
third-party cameras). Two backends, chosen with `AI2THOR_RENDER_BACKEND`:

- `vulkan`: an NVIDIA GPU (`gpu_device`);
- `lavapipe`: Mesa's CPU Vulkan driver; no GPU context is opened. Build Mesa with
  `-Dvulkan-drivers=swrast` and point `AI2THOR_LVP_ICD` at its `lvp_icd.*.json` (the loader then
  sees only lavapipe; Unity's automatic device pick rejects CPU devices, so device 0 is forced).
  `LP_NUM_THREADS` (default 2) sets the rasterizer threads. At 256x256 Ultra: ~160 ms and
  ~0.37 CPU-s per frame per controller, ~34 frames/s from 16 controllers x 2 threads, 2 s per
  scene load, ~1 GB RSS per controller.

**Service** (one resident controller per listed scene; HTTP, or HTTPS with a key pair):

```bash
AI2THOR_RENDER_BACKEND=lavapipe AI2THOR_LVP_ICD=/path/to/lvp_icd.x86_64.json \
python -m view_agent.envs.ai2thor._common.service.service --host 127.0.0.1 --port 8822 \
    --width 256 --height 256 --fieldOfView 90 --gpu_ids 0 --max_process 2 --max_workers 10 \
    --warm_scenes scenes.txt          # a file (one scene per line) or a comma list
```

**Corpus** (paper App. F.1: 120 FloorPlans, scene-disjoint 84 / 18 / 18, App. A.3 recipe):

```bash
python -m view_agent.envs._common.data_processing.generate_view_pairs --corpus ai2thor_zup \
    --profile paper_ai2thor --scene_split split.json --out_root <dir> --workers 16   # + --stage reoptions
python -m view_agent.envs.ai2thor._common.data_processing.validate_corpus_zup --root <dir> \
    --scene_split <dir>/scene_split.json --canonical_options --render_sample -1 --out <dir>/validation.json
```

Unity is deterministic inside one process but not bit-exact across processes (a few edge
pixels), so the validator's re-render check uses a tolerance. Mirrors are the exception: their
reflection in a third-party view depends on what was rendered before (it can show the outdoor
backdrop instead of the room), so a mirror region may differ between a stored view and a live render.

Evaluation: `view_agent/eval/configs/ai2thor_test.yaml` (`ai2thor_api_test.yaml` for frontier
APIs); `python -m view_agent.eval.paper_table <dump> --short_by gt_len` gives the paper's Table 31
split (Short = ground truth of at most 2 actions). Training: `view_agent/train/graphrl/vgd/configs/ai2thor_main_method.yaml`.
