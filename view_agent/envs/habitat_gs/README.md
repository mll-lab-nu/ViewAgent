# Habitat-GS

3D Gaussian Splatting scenes (129: 64 InteriorGS interiors and 65 scenes reconstructed by the Habitat-GS authors;
sources, terms and the scene list in `examples/build_data_habitat_gs/README.md`)
rendered by [Habitat-GS](https://github.com/zju3dv/habitat-gs). World is Y-up; the camera
is Habitat's default agent, a body that yaws plus a sensor that pitches
(`_common/manipulator.py`), so turning is ground-parallel and forward motion is horizontal
regardless of pitch. There is no roll.

| task | class | registry name | needs render service |
|---|---|---|---|
| P2V | `habitat_gs_p2v.env.HabitatGSP2V` | `HabitatGSP2V` | no |
| V2P | `habitat_gs_v2p.env.HabitatGSV2P` | `HabitatGSV2P` | no |
| IVP | `habitat_gs_ivp.env.HabitatGSIVP` | `HabitatGSIVP` -- ViewAgent interface, `concat` | yes |
| IVP (structured) | `habitat_gs_ivp.env.HabitatGSIVPStructured` | `HabitatGSIVPStructured` -- `ivp_history` protocol | yes |

Two things differ from the other corpora and are handled by the shared code through
per-row metadata:

- **Per-scene step size.** The translation step scales with the scene (0.25 m in a room,
  metres in a plaza) and is stored in each row's `meta.step_translation_m`. The env
  reconfigures the camera per episode and the success tolerance follows the step
  (`tol_scale_with_step`, on by default here), so "within one action" means the same thing
  everywhere.
- **Prompt wording.** `HabitatGSIVP` keeps this corpus' paper-era SUPPORTED ACTIONS /
  CAMERA MODEL text and quotes steps rounded to 2 decimals.

## Setup

Habitat-GS is a Habitat-Sim fork (zju3dv/habitat-gs), vendored as the git submodule
`vendor/habitat-gs` and built from source into its own conda env with `pip install -e .`
(it cannot share an interpreter with habitat-sim 0.3.3). Nothing lives outside the repo.
The submodule is third-party code: this repository records only its commit, and its license is determined by its
upstream authors (at the pinned commit its LICENSE file is the MIT License; later upstream versions use the Project
Registration License v1.0). Check the upstream terms before you use it.

```bash
export VIEWAGENT_ROOT=/path/to/ViewAgent
bash view_agent/envs/habitat_gs/scripts/install_env.sh            # conda env: habitat-gs; checks out the submodule
bash view_agent/envs/habitat_gs/scripts/download_data.sh client    # task jsonl + rendered views -> data/habitat_gs/
bash view_agent/envs/habitat_gs/scripts/download_data.sh service   # the Habitat-GS GS dataset (~30 GB) -> data/gs_scenes/; InteriorGS terms first (examples/build_data_habitat_gs)
```

## Render service

The Habitat-GS backend is a backend of the ScanNet-family service, so it reuses that
service's worker pool, GPU pinning and protocol.

```bash
#                                                     MAX_WORKERS GPU_IDS OMP_CAP PORT RESTART
bash view_agent/envs/habitat_gs/scripts/launch_service.sh 68      0,1,2,3 1       8812 86400
echo "http://<host>:8812" > $VIEWAGENT_ROOT/client_url_habitat_gs.txt
```

129 scenes and a scene-sticky pool mean more than ~17 workers per GPU buys nothing;
footprint is 0.8-2.3 GiB per worker. Set `PY_BIN` if the conda env is not at
`~/miniconda3/envs/habitat-gs`. `MAX_WORKERS_PER_SCENE` (default 1) caps how many workers
one scene may occupy; raise it when workers outnumber scenes, as on the test split.

Two backends rasterize the same gaussians. `habitat_gs` is the Habitat-GS fork;
`habitat_gs_splat` is gsplat, needs no CUDA-GL interop, and runs from the env that
`scripts/install_env.sh` builds (it has torch and gsplat). On a matched camera the two agree to correlation 0.994, but the fork's rasterizer
silently loses interop on some hosts and returns black frames without erroring, so
`habitat_gs_splat` is what the released evaluation uses. Select it with
`SCANNET_BACKEND=habitat_gs_splat`.

## Env config keys

Same keys as ScanNet minus `render_backend` / `scannet_root`; `tol_scale_with_step` defaults
to `true` (`tol_step_multiple: 1.0`), `pitch_limit_deg`
to `60`.

## Data processing

The corpus is built by the shared generator
`view_agent/envs/_common/data_processing/generate_view_pairs.py --corpus habitat_gs` (pairs
from simulated capture walks, greedy plans, distractors from other questions' plans, as for
ScanNet); `_common/data_processing/generate_data.py` is the Habitat-GS side of it (renderer,
navmesh walks, pose and image gates). Poses are shown and submitted in a Z-up frame
(`geometry.Y_UP_TO_Z_UP`); rows and renderer stay Y-up. `split_by_corpus.py` keeps the upstream train/val scene boundary;
`regenerate_top_down.py`, `review_top_down.py` and `promote_top_down.py` form the reviewed
top-down regeneration pipeline. `_common/render.py` is the in-process Habitat-GS renderer
those scripts (and the service) use; `_common/renderer.py` is the HTTP client the envs hold.
