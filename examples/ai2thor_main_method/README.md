# AI2-THOR main method (paper protocol), then the final-RL continuation

The main method on the AI2-THOR corpus (`build_data_ai2thor`) in the paper's App. F.1 setting: 3 rounds of
(PPO 60 steps -> view graph -> SFT 3 epochs) and **no** final RL; the final model is round 2's best SFT epoch. Then,
beyond the paper, the same run continued with the ScanNet main method's final RL (best dev-100 step, plateau stop
after 200 steps): the rounds are skipped from their DONE.json and only `final_rl` runs.

| | |
|---|---|
| Paper | Table 31 and the AI2-THOR row of Table 4 (App. F.1) |
| Config | `view_agent/train/graphrl/vgd/configs/ai2thor_main_method_local.yaml` (1 node x 8 GPUs; `ai2thor_main_method.yaml` = 2 nodes): env `Ai2ThorZupIVP` (the ScanNet camera in a Z-up world), dev subset = a seeded 100 of the 252 dev rows; everything else is the ScanNet recipe |
| Hardware / time (ours) | 2 nodes x 8 H100 (rollout memory 0.35): 3 rounds in about 4 h 20 min (46-61 s per PPO step); final-RL continuation about 9 h (50-60 s per step) |
| Render service | AI2-THOR on CPU lavapipe with the 102 train + dev scenes resident, at `VGD_CLIENT_URL` (default `http://127.0.0.1:8823`; `examples/setup/start_render_service_ai2thor.sh`); the test evaluation needs a service with the 18 test scenes (`AI2THOR_RENDER_URL`) |

## Steps

```bash
SCENES=exps/ai2thor_scenes_train_dev.txt PORT=8823 bash examples/setup/start_render_service_ai2thor.sh
export AI2THOR_CORPUS=$PWD/data/ai2thor VGD_BASE_MODEL=$PWD/models/Qwen2.5-VL-7B-Instruct
bash examples/ai2thor_main_method/run.sh paper --dry-run
bash examples/ai2thor_main_method/run.sh paper                      # 3 rounds, no final RL
bash examples/eval_checkpoint/run.sh exps/vgd/ai2thor_main_method_local --corpus ai2thor --tag ai2thor_paper
bash examples/ai2thor_main_method/run.sh final_rl                   # same run + schedule.final_rl=true
bash examples/eval_checkpoint/run.sh exps/vgd/ai2thor_main_method_local --corpus ai2thor --tag ai2thor_final_rl
# each evaluation also writes the Table 31 split (Short = ground truth of at most 2 actions): paper_table_gtlen.md
```

Evaluate the paper-protocol model before starting `final_rl`: both write the same `FINAL.json`.

## Expected result (ours, test: 252 per task; Short / Long = ground truth <= 2 / > 2 actions = 28 / 224)

| model | P2V / V2P | IVP S / L / All | IVP No-Submit | Overall | paper IVP |
|---|---|---|---|---|---|
| VGD 3 rounds, no final RL (paper protocol) | 6.7 / 32.5 | 78.6 / 54.0 / **56.7** | 79.8 | 32.0 | 73.7 / 58.9 / **61.1** |
| + final RL (beyond the paper) | 19.8 / 30.6 | 85.7 / 75.4 / **76.6** | 86.9 | 42.3 | not in the paper |
| Qwen2.5-VL-7B base | 28.6 / 22.2 | 3.6 / 0.0 / 0.4 | - | 17.1 | 13.2 / 4.2 / 5.6 |

The paper-protocol row is within the paper's number (61.1 lies in our 95% interval [50.6, 62.7]). The final RL adds
+19.8 IVP (paired McNemar p = 1.1e-07; best step 260, dev-100 0.43 -> 0.76) and +13.1 P2V. After training, P2V drops
to 6.7 because 139 of 252 multiple-choice replies use IVP navigation actions, a behaviour the paper also reports on
ViewSuite. Our Short split has only 28 rows (paper 38), so Short is noisy.
