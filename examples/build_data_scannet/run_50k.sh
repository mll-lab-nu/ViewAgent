#!/usr/bin/env bash
# The ScanNet 50K corpus: the paper's ~55K-pair corpus minus the benchmark (ViewSuite-50K next to ViewSuite-5K,
# paper Sec. 2.2 / App. A.1), on the benchmark's recipe (paper App. A.3 / Table 9) in the default setting.
# Released for scaling studies; no experiment of the paper trains or evaluates on it.
#
#   bash examples/build_data_scannet/run_50k.sh <step>       steps, in order (run.sh's steps come first):
#     check      regenerate 3 benchmark scenes with the benchmark's settings: rows and images must equal the first
#                build's (same renderer, same code) before anything new is generated
#     plan       scene plan: the benchmark's scene split, 10 x the benchmark's pairs per scene, the released
#                scenes outside the benchmark (39 with samples) in train at 10 x their released samples
#                -> PLAN (283 scenes, 50,390 pairs: train / dev / test 41,310 / 3,780 / 5,300)
#     scenes     pairs, perturbation distractors and rows per scene, then the merge (seed 1, 20 simulated capture
#                walks per scene instead of 2, no pair identical to a benchmark pair) -> SCANNET_50K
#     reoptions  canonical, exchangeable P2V / V2P distractors (pools: this corpus's own train / dev + test answers)
#     validate   schema / replay / paper filters / canonical options / scene split (the plan's) / re-render of
#                RENDER_SAMPLE stored images, then the text-only option-bias battery
#     overlap    pairs repeating, or nearly repeating, a benchmark pair (same scene) -> SCANNET_50K/overlap.json
#     checksums  SHA256SUMS over the corpus (build intermediates under _shards/ excluded)
#     all        plan, scenes, reoptions, validate, overlap, checksums
# Pythons: PY (the repo env: plan, overlap, checksums), HABITAT_PY (the habitat env: check, scenes, reoptions,
# validate), BIAS_PY (default PY; needs scikit-learn for the option-bias battery's learned rule).
# Paths as in run.sh, plus SCANNET_50K (data/scannet_50k) and PLAN (SCANNET_50K/scene_plan.json).
# GPUS (0,1,2,3), WORKERS (10), REOPT_WORKERS (WORKERS), RENDER_SAMPLE (10000), SEED (1), WALKS (20).
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
HERE=$REPO/examples/build_data_scannet
cd "$REPO"
export VIEWAGENT_ROOT=$REPO PYTHONPATH="$REPO:$REPO/VAGEN${PYTHONPATH:+:$PYTHONPATH}"
PY=${PY:-python3}; HPY=${HABITAT_PY:?HABITAT_PY=<python of the habitat env (scripts/install_service.sh scannet)>}
SRC_HABITAT=${SRC_HABITAT:-$REPO/data/viewagent15k_scannet_habitat}
export SCANNET_SCANS=${SCANNET_SCANS:-$REPO/data/viewagent_scannet/scans}
export SCANNET_WALK_POINTS=${SCANNET_WALK_POINTS:-$REPO/data/_scannet_points}
FIRST=${FIRST_BUILD_ROOT:-$REPO/data/scannet_first_build}; BENCH=${SCANNET_CORPUS:-$REPO/data/scannet}
OUT=${SCANNET_50K:-$REPO/data/scannet_50k}; PLAN=${PLAN:-$OUT/scene_plan.json}
GPUS=${GPUS:-0,1,2,3}; WORKERS=${WORKERS:-10}
export HABITAT_SIM_LOG=quiet MAGNUM_LOG=quiet
GEN=(-m view_agent.envs._common.data_processing.generate_view_pairs --corpus scannet --profile paper
     --src_root "$SRC_HABITAT" --scene_plan "$PLAN" --exclude_corpus "$BENCH" --seed "${SEED:-1}"
     --walks_per_scene "${WALKS:-20}" --out_root "$OUT" --gpus "$GPUS")
step() {
  case "$1" in
    check)
      T=$(mktemp -d)
      "$HPY" "$HERE/reproduce_check.py" --first_build "$FIRST" --src_root "$SRC_HABITAT" \
        --scenes scene0011_00,scene0030_00,scene0518_00 --gpu "${GPUS%%,*}" --tmp "$T/out" --out "$T/summary.json" ;;
    plan)
      "$PY" "$HERE/scene_plan.py" --benchmark "$BENCH" --source "$SRC_HABITAT" --factor 10 --extra_split train \
        --out "$PLAN" ;;
    scenes)
      "$HPY" "${GEN[@]}" --stage all --workers "$WORKERS" ;;
    reoptions)
      "$HPY" "${GEN[@]}" --stage reoptions --workers "${REOPT_WORKERS:-$WORKERS}" ;;
    validate)
      "$HPY" -m view_agent.envs.scannet._common.data_processing.validate_corpus --root "$OUT" --src_root "$SRC_HABITAT" \
        --scene_plan "$PLAN" --canonical_options --render_sample "${RENDER_SAMPLE:-10000}" --gpu "${GPUS%%,*}" \
        --out "$OUT/validation.json"
      "${BIAS_PY:-$PY}" -m view_agent.envs._common.data_processing.option_bias_check --corpus "scannet_50k=$OUT" \
        --corpus "benchmark=$BENCH" --splits train,dev,test --max_rate 0.30 --out "$OUT/option_bias.json" \
        || echo "[option_bias] gate exceeded (the benchmark exceeds it too: see README)" ;;
    overlap)
      "$PY" "$HERE/overlap_check.py" --corpus "$OUT" --reference "$BENCH" --out "$OUT/overlap.json" ;;
    checksums)
      "$PY" "$HERE/sha256_manifest.py" "$OUT" ;;
    *) echo "unknown step: $1" >&2; exit 2 ;;
  esac
}
S=${1:?usage: run_50k.sh check|plan|scenes|reoptions|validate|overlap|checksums|all}
if [ "$S" = all ]; then for s in plan scenes reoptions validate overlap checksums; do echo "== $s"; step "$s"; done
else step "$S"; fi
