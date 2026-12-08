# ScanNet

Real indoor scans (286 scenes) rendered with Habitat-Sim. World is Z-up; the camera is an
OpenCV pinhole moved directly as a c2w matrix (`_common/manipulator.py`). Roll exists in
the camera but IVP's navigation vocabulary does not use it.

| task | class | registry name | needs render service |
|---|---|---|---|
| P2V | `scannet_p2v.env.ScanNetP2V` | `ScanNetP2V` | no |
| V2P | `scannet_v2p.env.ScanNetV2P` | `ScanNetV2P` | no |
| IVP | `scannet_ivp.env.ScanNetIVP` | `ScanNetIVP` -- ViewAgent interface, `concat` | yes |
| IVP (structured) | `scannet_ivp.env.ScanNetIVPStructured` | `ScanNetIVPStructured` -- `ivp_history` protocol (GRAIL recipe) | yes |

## Setup

```bash
export VIEWAGENT_ROOT=/path/to/ViewAgent
bash view_agent/envs/scannet/scripts/install_env.sh            # conda env `habitat` (habitat-sim headless) + view_agent[service]
bash view_agent/envs/scannet/scripts/download_data.sh client   # task jsonl + views -> data/viewagent15k_scannet/
bash view_agent/envs/scannet/scripts/download_data.sh service  # scene meshes (~32 GB) -> data/viewagent_scannet/scans/
```

Habitat-Sim is the renderer everywhere: the released views were rendered with it, and the
service defaults to it (`SCANNET_BACKEND`, `--backend`). The 3DGS path below is a deliberate
swap for the renderer comparison, not an alternative default. The dataset repo is gated; log
in with `hf auth login` first.

## Render service

Only IVP renders on the fly. The service runs Habitat-Sim workers, one resident scene per
worker, each pinned to an explicit GPU (`gpu_device_id`), so it spreads across cards
natively.

```bash
#                                                  MAX_WORKERS GPU_IDS OMP_CAP PORT RESTART
bash view_agent/envs/scannet/scripts/launch_service.sh 192     0,1,2,3 1       8767 86400
echo "http://<host>:8767" > $VIEWAGENT_ROOT/client_url.txt
```

`MAX_WORKERS / len(GPU_IDS)` scenes stay cached per GPU. Size it to VRAM and cores: ~48
workers per 96 GB card on a 256-core host, ~32 per 24-48 GB card on 32 cores. The
interpreter is `HABITAT_PY` (default `~/miniconda3/envs/habitat/bin/python`).

The supervisor restarts the service every `RESTART` seconds, reaps orphaned workers and
raises the fd limit (192 workers need it). Several services can be listed in
`client_url.txt` separated by `;` on one line; the client routes each scene to one service
by rendezvous hashing so its mesh stays resident.

Stress it: `python view_agent/envs/scannet/tests/stress_render_service.py --url=http://host:8767 --num_clients=192 --scene_folder_path=data/viewagent_scannet/scans`.

## Env config keys

```yaml
jsonl_path: data/viewagent15k_scannet/interactive_view_planning_test.jsonl
render_backend: client            # client (service) | habitat (in-process, needs scannet_root + the habitat env)
client_url_file_path: client_url.txt
scannet_root: data/viewagent_scannet/scans   # habitat backend only
image_size: [512, 512]
format: action_legacy             # ScanNetIVP: action_legacy | eval_mode (<think>..</think><action>..</action>, answer(...))
                                  # ScanNetIVPStructured: answer | free_think | graphrl | grail, plus max_actions_per_turn: 4
max_turns: 10
camera_local_movement: false      # default; true = a legacy camera-local corpus (view_agent/envs/ACTION_SPACE.md)
```

## 3D Gaussian Splatting renderer

The same scenes also render from 3DGS reconstructions (SceneSplat-7K, HF
`GaussianWorld/scannet_mcmc_3dgs` -> `data/scannet_3dgs_mcmc/<scene>/ckpts/point_cloud_30000.ply`):
that is the paper's Table 3 GS block, a renderer swap with everything else held fixed. Cameras
are OpenCV in ScanNet's own frame for both renderers, so poses pass straight through.

```bash
# re-render a task split (P2V / V2P read images straight from disk)
$GSPLAT_PY -m view_agent.envs.scannet._common.data_processing.render_gsplat_test \
    --src data/viewagent15k_scannet \
    --out data/viewagent15k_scannet_gsplat --gs_root data/scannet_3dgs_mcmc
# IVP renders live, through the service's `gsplat` backend
bash view_agent/envs/scannet/scripts/launch_service_gsplat.sh 10 0 1 8768 86400
```

`GSPLAT_PY` is an env with torch + gsplat (habitat-sim 0.3.3 cannot share an interpreter with
it); a worker holds one scene (~250 MB) plus a CUDA context, so size the pool by GPU memory.
Eval config: `view_agent/eval/configs/suite/scannet_gs_test.yaml` (corpus `scannet_gs`).

## Data processing

`_common/data_processing/regen_viewsuite_habitat.py` re-renders the Open3D-era corpus with
Habitat-Sim and `package_viewsuite_habitat.py` packages the result. Cross-corpus tools
(legacy-corpus conversion, scene-disjoint splits) live in `envs/_common/data_processing/`.

## Troubleshooting: `eglInitialize failed` in a container

Habitat-Sim renders through EGL, which needs the NVIDIA *graphics* user-space libraries,
not only the CUDA ones. Many GPU container images (including plain `nvidia/cuda`) ship
without `libEGL_nvidia.so`, so EGL falls back to Mesa (`50_mesa.json`) and fails. Check
with `ls /usr/share/glvnd/egl_vendor.d/`. Fix without touching the host: extract the
libraries from the driver installer that matches `nvidia-smi`'s version exactly, and
register the glvnd vendor file:

```bash
V=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
curl -sLo nv.run https://us.download.nvidia.com/XFree86/Linux-x86_64/$V/NVIDIA-Linux-x86_64-$V.run
sh nv.run --extract-only --target nvx && mkdir -p /usr/lib/nvidia-egl
for f in libEGL_nvidia libGLESv2_nvidia libGLESv1_CM_nvidia libGLX_nvidia libnvidia-eglcore libnvidia-glcore \
         libnvidia-glsi libnvidia-tls libnvidia-glvkspirv libnvidia-gpucomp libnvidia-allocator; do
  cp nvx/$f.so.$V /usr/lib/nvidia-egl/; done
ln -sf /usr/lib/nvidia-egl/libEGL_nvidia.so.$V /usr/lib/nvidia-egl/libEGL_nvidia.so.0
ln -sf /usr/lib/nvidia-egl/libnvidia-allocator.so.$V /usr/lib/nvidia-egl/libnvidia-allocator.so.1
echo /usr/lib/nvidia-egl > /etc/ld.so.conf.d/zz-nvidia-egl.conf && ldconfig
printf '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}\n' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json
```
