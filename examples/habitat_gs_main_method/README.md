# Habitat-GS main method (beyond the paper)

The paper evaluates Habitat-GS zero-shot only (Table 32: "No model is trained on Habitat-GS"). This trains the ScanNet
main method unchanged on the Habitat-GS corpus (`build_data_habitat_gs`), the only corpus with outdoor
scenes: 3 x (PPO 60 steps -> view graph -> SFT 3 epochs) -> final PPO with the best dev-100 step and the plateau stop.

| | |
|---|---|
| Paper | none (Table 32 has zero-shot rows only) |
| Config | `view_agent/train/graphrl/vgd/configs/habitat_gs_main_method_local.yaml` (1 node x 8 GPUs; `habitat_gs_main_method.yaml` = 2 nodes): env `HabitatGSIVP` with the corpus's per-scene step (quoted in the prompt) and success within 1 step and 30 deg (`tol_scale_with_step`); graph nodes merge below 0.5 x the scene's step and 15 deg; the image filter's void colour is black (gsplat's empty space); dev subset `configs/habitat_gs_dev100.json` |
| Hardware (ours) | 2 nodes x 8 H100 (rollout memory 0.35), one gsplat service per GPU next to training; best step 580 (dev-100 0.73), plateau stop |
| Render service | gsplat (CUDA only) at `VGD_CLIENT_URL` (default `http://127.0.0.1:8814`; several: `;`-separated, `RENDER_ROUTE_POLICY=scene_hash`) |

## Steps

```bash
export HABITAT_GS_CORPUS=$PWD/data/habitat_gs \
       VGD_BASE_MODEL=$PWD/models/Qwen2.5-VL-7B-Instruct VGD_CLIENT_URL=<gsplat service URL(s)>
bash examples/habitat_gs_main_method/run.sh --dry-run
bash examples/habitat_gs_main_method/run.sh
bash examples/eval_checkpoint/run.sh exps/vgd/habitat_gs_main_method_local --corpus habitat_gs   # HABITAT_GS_RENDER_URL: test scenes
```

## Expected result (ours, test: 235 per task; Short / Long = ground truth <= 5 / >= 6 actions = 81 / 154)

| model | P2V / V2P | IVP S / L / All | IVP No-Submit | Overall |
|---|---|---|---|---|
| VGD main method | 20.9 / 38.7 | 76.5 / 61.0 / **66.4** | 77.0 | 42.0 |
| Gemini 3.1 Pro (zero-shot, best) | 73.6 / 74.5 | 27.2 / 20.8 / 23.0 | - | 57.0 |
| Qwen2.5-VL-7B base | 28.9 / 26.0 | 0.0 / 0.0 / 0.0 | - | 18.3 |

The recipe transfers to 3DGS scenes with outdoor content: IVP 0.0 -> 66.4 (InteriorGS `interior_*` / Habitat-GS reconstructions `scene01`-`scene65`: 69.2 / 62.9), far
above every zero-shot model; Long (61.0) beats Gemini's Short (27.2). There is no paper number to compare with.
