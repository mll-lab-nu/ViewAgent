# Downstream GRPO: does View Graph Distillation make a better starting point?

Table 7 / Table 26 of the paper: GRPO on single-turn spatial tasks from two start models, Base (the untrained
Qwen2.5-VL-7B-Instruct) and Ours (the ScanNet main method's final model), compared before and after training.

| | |
|---|---|
| Paper | Table 7, Table 26, App. D.2 |
| Tasks | `p2v_v2p`: P2V + V2P jointly on the ScanNet train split minus 17 held-out scenes (2 x 3,119 training rows; the held-out 2 x 300 rows validate); evaluated on the dev split (378 + 378). `mindcube`: MindCube training data with a held-out slice; evaluated on MindCube-Tiny (1,050 questions) |
| Recipe | GRPO (no critic, no filter), n = 8 rollouts, actor lr 1e-6, no KL, train batch 64 prompts, mini-batch 32, 401 steps at most; validation every 20 steps on the held-out slice, best step kept, plateau stop after 200 steps (`view_agent/train/downstream/configs/{p2v_v2p,mindcube}.yaml`, one VGD controller stage) |
| Hardware / time (ours) | 1 node x 8 H100 per run (rollout memory 0.35), about 8-11 h per run; 4 runs + 12 evaluations |
| Start "Ours" | the main method's `final_rl/best_hf`, saved in fp32: converted to bf16 with `to_bf16.py` (the same cast SGLang applies when it loads fp32 weights) |

## Steps

```bash
python examples/downstream_grpo/to_bf16.py exps/vgd/scannet_main_method_local/final_rl/best_hf models/scannet_main_method_local_best_hf_bf16
B=models/Qwen2.5-VL-7B-Instruct; O=models/scannet_main_method_local_best_hf_bf16
# without your own run: python examples/downstream_grpo/to_bf16.py models/VGD-Qwen2.5-VL-7B-ScanNet $O  (the released checkpoint)
# MindCube: the public MindCube data.zip -> data/mindcube (raw/, other_all_image/; MINDCUBE_ROOT)
hf download MLL-Lab/MindCube data.zip --repo-type dataset --local-dir data/_mindcube_zip
unzip -q data/_mindcube_zip/data.zip -d data/_mindcube_zip && mv data/_mindcube_zip/data data/mindcube
bash examples/downstream_grpo/eval.sh pre_base $B p2v_v2p;  bash examples/downstream_grpo/eval.sh pre_ours $O p2v_v2p
bash examples/downstream_grpo/eval.sh pre_base $B mindcube; bash examples/downstream_grpo/eval.sh pre_ours $O mindcube
for t in p2v_v2p mindcube; do
  bash examples/downstream_grpo/run.sh $t base $B; bash examples/downstream_grpo/run.sh $t ours $O   # one at a time
done
R=exps/vgd/ds_p2v_v2p_base                                      # for each of the 4 runs:
bash examples/downstream_grpo/eval.sh post_base_best $R/final_rl/best_hf p2v_v2p
bash examples/downstream_grpo/eval.sh post_base_last \
  $R/final_rl/verl_checkpoints/global_step_$(cat $R/final_rl/verl_checkpoints/latest_checkpointed_iteration.txt)/actor/huggingface p2v_v2p
python examples/downstream_grpo/val_curve.py $R               # held-out validation curve, best step, early stop
python examples/downstream_grpo/make_table7.py                # -> exps/table7/table7.md / .json
```

`run.sh` writes the env yamls of the run (training rows + held-out slice; the corpus files must match the split's
sha256), then starts the controller (`SMOKE=1`: 2 steps of 8 prompts). `eval.sh` runs `eval_checkpoint` and adds
the reply-format split (`format_split.py`: letter / navigation / other replies, both answer rules re-scored).

## Expected result (ours; accuracy %, pre -> post at the best held-out step [last checkpoint])

| start | P2V | V2P | MindCube |
|---|---|---|---|
| Base (ours) | 28.8 -> **43.9** [43.4] | 25.9 -> **39.7** [40.2] | 32.1 -> **62.7** [62.8] |
| Base (paper) | 32.1 -> 45.1 | 29.2 -> 44.8 | 33.0 -> 56.3 |
| Ours (ours) | 25.1 -> **51.9** [50.5] | 32.3 -> **50.5** [46.6] | 38.2 -> **71.5** [71.5] |
| Ours (paper) | 25.7 -> 57.3 | 31.6 -> 52.8 | 33.1 -> 66.2 |

Table 7 reproduces: after training Ours beats Base on all three tasks, +7.9 / +10.8 / +8.9 points (paired McNemar
p = 0.0101 / 0.00115 / 2.6e-07; the paper's gaps +12.2 / +8.0 / +9.9). After training both starts answer in the letter
format, so the gap is not a format effect. MindCube is scored with its lenient rule (a letter, `answer(x)` or the letter
with its option text; Base scores 0 under the strict rule before and after). MindCube Base's steps 400-401 degenerate
in some replies (its clean step 380 scores 61.1; the conclusion is unchanged). P2V + V2P training lowers Ours' IVP
dev-100 from 55 to 50 (best) / 33 (last).

## Files

| file | what |
|---|---|
| `run.sh` | one downstream GRPO run (task x start) |
| `eval.sh` | one Table 7 evaluation (pre / post) + reply-format split |
| `to_bf16.py` | fp32 -> bf16 copy of an HF checkpoint, verified bit-exact |
| `val_curve.py` | held-out validation curve of a run |
| `format_split.py` | reply forms and both answer rules of an MCQ dump (needs view_agent + VAGEN importable) |
| `make_table7.py` | Table 7 from the evals and runs: Wilson intervals, paired McNemar tests, reply formats, MindCube by setting, IVP dev-100 |
