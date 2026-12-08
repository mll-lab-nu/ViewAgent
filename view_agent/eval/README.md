# Evaluation

Evaluation is VAGEN's evaluator (`VAGEN/vagen/evaluation`) with ViewAgent's environments
and harness registered on top. `python -m view_agent.eval` is `python -m vagen.evaluation`
plus that registration; configs, CLI overrides, resume and output layout are VAGEN's.

```bash
bash examples/eval_zero_shot/suite/run_suite.sh examples/eval_zero_shot/suite/configs/api_models.yaml    # models x tasks from a yaml (see examples/eval_zero_shot/suite/README.md)
python -m view_agent.eval --config view_agent/eval/configs/suite/scannet_test.yaml backends.openrouter.model=...   # one suite config
python -m view_agent.eval.summarize exps/eval/google_gemini-3.8-flash     # Short / Long / All table
```

| module | what |
|---|---|
| `suite.py` | multi-model, multi-task runner from a yaml: API models, or checkpoints served by SGLang; jobs, repair pass, per-model and cross-model tables |
| `services.py` | render services for IVP: one worker per distinct test scene, spread over the GPUs; `plan / start / status / stop` |
| `serve.py` | SGLang server for a checkpoint (data parallel by default), wait for it, stop it |
| `summarize.py` | Short / Long / All table from VAGEN's summary.json files |
| `split_config.py` | one corpus config -> MCQ and IVP job files |

`examples/eval_zero_shot/suite/` holds the thin shell entry points and the annotated suite yamls.

## Configs

| file | what |
|---|---|
| `configs/_base.yaml` | the paper protocol in the default setting (Habitat-Sim renders at a native 256x256, the default action space): a local OpenAI-compatible server, greedy decoding with 1,024 new tokens per call; `corpus` = `SCANNET_CORPUS` (default `data/scannet`) |
| `configs/<corpus>_test.yaml`, `configs/<corpus>_dev.yaml` | the three tasks of one corpus (`scannet`, `ai2thor`, `habitat_gs`): P2V / V2P with the paper's `answer(x)` prompt, IVP with `protocol: paper` (which also logs No-Submit); dumps in `exps/eval/<EVAL_TAG>/<config name>/` |
| `configs/<corpus>_api_test.yaml` | the same test split through a frontier API model (`FRONTIER_MODEL`; dumps in `exps/eval/frontier/`) |
| `configs/scannet_ivp_nosnap.yaml`, `configs/mindcube_test.yaml` | ScanNet IVP without snapping; MindCube-Tiny (the downstream experiment of `examples/downstream_grpo/`) |
| `configs/suite/_base.yaml` | the released-task-set suite: backend (VAGEN main's single OpenRouter-format backend; a local SGLang/vLLM via `base_url`), decoding (temperature 0, `max_tokens` 8192, `reasoning.effort: low`), concurrency |
| `configs/suite/<corpus>_test.yaml` | the three tasks of one corpus on its test split; `n_envs` = test rows, `seed: [1, N, 1]` covers every row once |
| `configs/suite/_base.yaml` + `<corpus>_test.yaml` | the single source of truth of the suite; `suite.py` derives the per-job files from them |

`examples/eval_zero_shot/run_base_model.sh` serves a model with SGLang on one GPU and runs the paper
configs; `examples/eval_checkpoint/` runs them data-parallel (one server per GPU, merged into
`<out>/rollouts/`); `python -m view_agent.eval.paper_table <dump_dir>` prints Short (d < 3) / Long / All,
Default and No-Submit.

IVP uses the default `<Corpus>IVP` env (ViewAgent interface, `format: action_legacy`) under
`harness: concat`; P2V and V2P use VAGEN's `no_concat`. IVP needs the corpus's render service running and its URL in
`$VIEWAGENT_ROOT/client_url*.txt` (see each corpus README).

Images are handed to the model at 256x256 (`image_size`; renders stay at the dataset's 512 and are downscaled). `max_tokens` is large on purpose: reasoning models spend the budget on hidden thinking
first, and a small cap comes back as an EMPTY reply, which VAGEN records as a 0-turn
episode with `finish_reason=empty_generation` rather than retrying.

## Short / Long / All

`summarize.py` reports every task on short-horizon samples, long-horizon samples and all
samples, plus success by ground-truth action length and by length bin (2, 3-5, 6-8, 9+).
The horizon is the length of the sample's ground-truth action sequence
(`meta.gt_action_seq_letters` for P2V, the `gt_label` option of
`meta.option_action_seq_letters` for V2P, `gt_action_seq` for IVP); it is looked up from
each episode's `jsonl_idx`, so nothing is re-run. `--short-max` sets the split: default
5 (the test sets of the default action space contain lengths 2-10 and IVP success drops sharply past 5);
`--short-max 2` reproduces the paper's original convention on the legacy data.

## Output

```
exps/eval/<EVAL_TAG>/<corpus>/tag_<corpus>_<task>/
├── summary.json          success_rate, avg_cumulative_reward, per-episode rows
└── <timestamp>-<id>/     sft.json (the exchange, one sharegpt sample per conversation),
                          transcript.txt, metrics.json, assistant_texts.json, images/<sha1>.png
```

The suite writes this layout; the paper configs write the same files to
`exps/eval/<EVAL_TAG>/<config name>/tag_<tag_id>/` (`<out>/rollouts/tag_<tag_id>/` through `eval_data_parallel.sh`).
`EVAL_TAG` defaults to the model name with `/` and `:` replaced by `_`. Re-running the
same model resumes (`run.resume=skip_completed`).

## Running the render services for IVP

`python -m view_agent.eval.services start --gpus 0,1,2,3,4,5,6,7 --replicas api` (or
`run_suite.sh`, which does it itself). A service instance holds one scene per worker and
dispatches by scene id, so its worker count equals the number of distinct test scenes and a
scene has one render process per instance; `--replicas` starts R instances per service
(ports base + 10 i) and the client balances requests over them by load:

| service | test scenes = workers / instance | base port | env | VRAM / worker |
|---|---|---|---|---|
| ScanNet (Habitat-Sim) | 29 | 8767 | `HABITAT_PY`, `SCANNET_ROOT` | ~0.22 GB |
| AI2-THOR | 18 | 8765 | `AI2THOR_PY` | ~0.3 GB |
| Habitat-GS | 16 | 8812 | `HABITAT_GS_PY`, `HABITAT_GS_ROOT` | ~1.05 GB |

Presets for 8 x 80 GB: `api` 4/4/3 (236 workers, ~12 GB per GPU) when the GPUs only hold the
services; `local` 2/2/2 (~7 GB per GPU) next to an SGLang server (`mem_fraction_static: 0.85`).
