# ScanNet main method: View Graph Distillation

The paper's method (Algorithm 1) on the ScanNet corpus (`build_data_scannet`) with Qwen2.5-VL-7B-Instruct: three rounds of
self-exploration and view graph distillation, then a final RL stage.

Per round k = 0, 1, 2:
1. **RL**: PPO for 60 steps (train batch 128, mini-batch 128, actor lr 1e-6, critic lr 1e-5; Table 17) from the
   current model; every episode is recorded and merged into a persistent view graph (nodes = views, merged below
   0.25 m and 15 deg; edges = actions) while RL runs.
2. **Graph**: final merge and a snapshot with replay validity (Table 19 / 20).
3. **SFT data**: paths sampled from the graph become three task types: planning demonstrations (3-5 actions,
   20 per scene), view-difference estimation and its multiple-choice form (15 per scene each).
4. **SFT**: LLaMA-Factory, 3 epochs from the round's RL model, best epoch by eval loss (Table 18).

Then **final RL**: PPO from round 2's SFT model, validation on a fixed 100-pair dev subset every 20 steps, the best
step kept (`final_rl/best_hf`), stopped after 200 steps without a new best (at most 1,000 steps).

| | |
|---|---|
| Paper | Table 3 "Our Method"; Algorithm 1, Sec. 4, App. C |
| Config | `view_agent/train/graphrl/vgd/configs/scannet_main_method_local.yaml` (1 node x 8 GPUs; = `scannet_main_method.yaml` + single-node settings: rollout memory 0.4 of the free GPU memory, local SFT launcher). `scannet_main_method.yaml` = the 2-node variant (needs a Ray cluster across the hosts; see the storage contract in `controller.py`) |
| Hardware / time (ours) | 1 node x 8 H200 141 GB next to the ScanNet render service, about 36 h: PPO steps 97-134 s (rounds 0-2), final PPO 134 s per step; final PPO stopped at step 600, best step 400 (dev-100 0.57). On 80 GB GPUs set `rl.gpu_memory_utilization=0.35` |
| Needs | the corpus (`build_data_scannet`), the ScanNet render service at `VGD_CLIENT_URL` (default `http://127.0.0.1:10100`, as `examples/setup/start_render_service_scannet.sh` serves it; with self-signed TLS set `RENDER_TLS_NO_VERIFY=1`), the base model (`VGD_BASE_MODEL`), the pinned env (`VAGEN_PY`) |

## Steps

```bash
export VGD_BASE_MODEL=$PWD/models/Qwen2.5-VL-7B-Instruct VAGEN_PY=<python of the pinned env>
export VGD_TRAIN_JSONL=$PWD/data/scannet/interactive_view_planning_train.jsonl \
       VGD_DEV_JSONL=$PWD/data/scannet/interactive_view_planning_dev.jsonl VGD_CLIENT_URL=<render service>
bash examples/scannet_main_method/run.sh --dry-run        # the resolved config and every stage command
SMOKE=1 bash examples/scannet_main_method/run.sh          # optional: minimum-size end-to-end run first
bash examples/scannet_main_method/run.sh                  # the run (detached; rerun to resume after an interruption)
bash examples/scannet_main_method/run.sh --status         # progress (<exp>/pipeline.log); --stop stops everything it started
bash examples/eval_checkpoint/run.sh exps/vgd/scannet_main_method_local   # test split of the final model
```

The run lives in `exps/vgd/scannet_main_method_local/` (`VGD_EXP_ROOT`): `iter_00k/{rl,graph,sft_data,sft}`, `graph/`
(the view graph and its per-round snapshots), `final_rl/` (`best_hf`, `validation/`, `keeper_state.json`),
`FINAL.json` (the final model), `config.yaml` (the resolved config). Every RL stage logs the stack check;
`STACK_CHECK_STRICT=1` makes a mismatch fatal. `WANDB_API_KEY` adds W&B logging.

## Expected result (ours, test: 530 per task; Short / Long by view distance d < 3 / >= 3)

| | IVP S / L / All | IVP No-Submit | P2V | V2P |
|---|---|---|---|---|
| ours (single run) | 66.3 / 50.1 / **55.8** | 67.4 | 27.0 | 33.0 |
| paper Table 3 | 66.8 / 37.3 / **47.7** | - | - | - |
| base model (ours) | 1.1 / 0.0 / 0.4 | - | 28.5 | 27.9 |

The main finding holds: the 7B agent goes from 0.4 to 55.8 IVP and passes the best zero-shot model (Gemini 3.1 Pro,
24.0). The gain over the paper is mostly on Long; the setting differs (renderer, action space), so read it as "the
method works here", not as a better method. P2V / V2P stay near the base model: the trained model often answers
the multiple-choice tasks in the IVP action format.

## Second backbone: InternVL3-8B (paper Table 4, Table 25)

`view_agent/train/graphrl/vgd/configs/scannet_main_method_internvl3.yaml` runs the same recipe on 2 nodes (like
`scannet_main_method.yaml`, needs a Ray cluster) with `OpenGVLab/InternVL3-8B-hf` as `VGD_BASE_MODEL`. Before the
first run, add `"tie_word_embeddings": false` at the top level of the model's `config.json`; the header of the config
explains this and the other model-family settings. Start it with
`CONFIG=view_agent/train/graphrl/vgd/configs/scannet_main_method_internvl3.yaml bash examples/scannet_main_method/run.sh`.

| | IVP S / L / All | IVP No-Submit | P2V | V2P |
|---|---|---|---|---|
| ours (single run; final PPO stopped at step 680, best step 480) | 81.8 / 59.2 / **67.2** | 75.8 | 23.6 | 30.6 |
| base model (ours) | 0.0 / 0.0 / 0.0 | 5.3 | 31.9 | 27.5 |
| paper Table 25 (a 400-step RL stage; Short / Long by path length <= 5 / >= 6) | 35.1 / 7.4 / 20.2 | - | - | - |

## Other files

- The launcher behind `run.sh`: `view_agent/train/graphrl/vgd/launch/local.sh` (shared by every VGD example).
