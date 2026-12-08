# Evaluate a checkpoint -> paper-format table

One HF checkpoint on a test split (or the dev subsets of Table 5 / Table 7), on one node, data parallel over
its GPUs, under the protocol of every result table in examples/: ReAct prompts, greedy decoding (temperature 0,
top_p 1, repetition_penalty 1.0), 1,024 tokens per call, IVP protocol `paper` (at most 4 actions per turn, 10 turns
including the answer, success within 0.5 m and 30 deg inclusive). Output: P2V / V2P / IVP success, Short / Long / All,
IVP No-Submit.

| | |
|---|---|
| Paper | every result table (Table 3, 4, 5, 7, 22, 23, 26, 31, 32) |
| Hardware / time | one node, one SGLang server per GPU (fa3 attention, eager); a 7B model on 8 GPUs: about 10 min (AI2-THOR, Habitat-GS) to 26 min (ScanNet test) |
| Needs | the corpus (`build_data_*`), the render service of the corpus for IVP (`setup`), the pinned env (`PY`) |

## Steps

```bash
bash examples/eval_checkpoint/run.sh exps/vgd/scannet_main_method_local                      # the model FINAL.json names
bash examples/eval_checkpoint/run.sh <hf model dir> --tag my_model                  # any HF checkpoint
bash examples/eval_checkpoint/run.sh exps/vgd/scannet_supervision_plus_both --split dev              # dev: P2V / V2P 378 rows, IVP dev-100
bash examples/eval_checkpoint/run.sh <model> --corpus ai2thor                        # + paper_table_gtlen.md (Table 31 split)
bash examples/eval_checkpoint/run.sh <model> --corpus habitat_gs                     # Short = ground truth <= 5 actions
bash examples/eval_checkpoint/run.sh <model> --corpus mindcube                       # MindCube-Tiny (Table 7)
bash examples/eval_checkpoint/run.sh <model> --limit 16                              # smoke: 16 seeds per task
```

Data and services: `SCANNET_CORPUS` + `RENDER_URL` (ScanNet, default `data/scannet`), `AI2THOR_CORPUS` +
`AI2THOR_RENDER_URL`, `HABITAT_GS_CORPUS` + `HABITAT_GS_RENDER_URL`, `MINDCUBE_ROOT`. Other knobs are
`eval_data_parallel.sh`'s: `EVAL_GPUS`
(default 0-7), `PY` (python with view_agent + SGLang), `OUT` (default `exps/eval/<tag>`), `STACK_CHECK_STRICT=1`
(stop before any server starts when the stack differs from `requirements/`), `SERVER_TP` / `EVALS_PER_SERVER` /
`SERVER_URLS` for models that need several GPUs per server or servers started elsewhere. A rerun with the same `OUT`
resumes.

Output (`exps/eval/<tag>/`): `paper_table.md` / `.json`, `eval_manifest.json` (model, corpus file hashes, env name,
the stack check, the sampling of every request), `audit_summary.json` (every expected seed exactly once, finish
reasons, turn histogram, render / runtime errors), `rollouts/tag_*/<episode>/` (the per-episode dumps).

## How it works

`run.sh` picks the config of the corpus and split (`view_agent/eval/configs/`) and calls `eval_data_parallel.sh`:
one SGLang server per GPU, the rows split round-robin by seed over one evaluator per server (`data_parallel_shards.py plan`),
the shards merged and audited (`data_parallel_shards.py merge`), then the paper table. The union of the shards is exactly the
single-process run (every row once). `dev_subset_corpus.py` builds the dev-evaluation root: links to the P2V / V2P dev
files and the 100 IVP dev rows the VGD runs validate on (`view_agent/train/graphrl/vgd/configs/scannet_dev100.json`).

## Expected result

The numbers of each training folder's README (e.g. the ScanNet main method: IVP 66.3 / 50.1 / 55.8, No-Submit 67.4,
P2V 27.0, V2P 33.0). Our evaluations ran on one node of 8 GPUs with this script.
