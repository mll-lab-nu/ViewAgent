#!/usr/bin/env bash
# The ScanNet corpus (ViewSuite-5K rebuilt at 256 px in the default action space, paper App. A.3 / Table 9):
# train 3,419 / dev 378 / test 530 view pairs, each a P2V, a V2P and an IVP row, scene-disjoint 193 / 22 / 29 scenes.
#
#   bash examples/build_data_scannet/run.sh <step>       steps, in order:
#     rerender     re-render the released ViewSuite-15K (Open3D) with Habitat-Sim at its own cameras -> SRC_HABITAT
#                  (through the ScanNet render service: examples/setup)
#     walk_points  per-scene camera positions of that corpus -> SCANNET_WALK_POINTS (the capture-walk anchors)
#     pairs        view pairs, plans, perturbation distractors and rows (paper recipe) -> FIRST_BUILD_ROOT
#     reoptions    canonical, exchangeable P2V / V2P distractors on a hard-linked copy -> SCANNET_CORPUS (the corpus
#                  every evaluation reads; IVP rows and all initial / target images stay byte-identical)
#     validate     schema / replay / paper filters / canonical options / full re-render check, and the text-only
#                  option-bias battery (gate 30%; ours exceeds it on 3 rules by up to 5.7 points, see README)
#     all          every step
#   --dry-run before the step prints its commands (default: all) and checks that their code exists; runs nothing.
# Pythons: PY (the repo env: rerender, walk_points, option bias), HABITAT_PY (the habitat env of
# scripts/install_service.sh scannet: pairs, reoptions, validate).
# Paths (defaults below the repo root): SRC_OPEN3D (data/viewagent15k_scannet_open3d, the released corpus),
# SRC_HABITAT (data/viewagent15k_scannet_habitat), SCANNET_SCANS (data/viewagent_scannet/scans), SCANNET_WALK_POINTS
# (data/_scannet_points), FIRST_BUILD_ROOT (data/scannet_first_build), SCANNET_CORPUS (data/scannet). GPUS (0,1,2,3),
# WORKERS (10), RENDER_URL (rerender; default client_url.txt).
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
HERE=$REPO/examples/build_data_scannet
cd "$REPO"
. "$REPO/scripts/dry_run.sh"; dry_run_init "$@"; set -- ${DRY_ARGS[@]+"${DRY_ARGS[@]}"}
[ -f .env ] && { set -a; . ./.env; set +a; }
export VIEWAGENT_ROOT=$REPO PYTHONPATH="$REPO:$REPO/VAGEN${PYTHONPATH:+:$PYTHONPATH}"
[ "$DRY_RUN" = 1 ] && : "${HABITAT_PY:=<HABITAT_PY>}"
PY=${PY:-python3}; HPY=${HABITAT_PY:?HABITAT_PY=<python of the habitat env (scripts/install_service.sh scannet)>}
SRC_OPEN3D=${SRC_OPEN3D:-$REPO/data/viewagent15k_scannet_open3d}
SRC_HABITAT=${SRC_HABITAT:-$REPO/data/viewagent15k_scannet_habitat}
export SCANNET_SCANS=${SCANNET_SCANS:-$REPO/data/viewagent_scannet/scans}
export SCANNET_WALK_POINTS=${SCANNET_WALK_POINTS:-$REPO/data/_scannet_points}
FIRST=${FIRST_BUILD_ROOT:-$REPO/data/scannet_first_build}; CANON=${SCANNET_CORPUS:-$REPO/data/scannet}
GPUS=${GPUS:-0,1,2,3}; WORKERS=${WORKERS:-10}
export HABITAT_SIM_LOG=quiet MAGNUM_LOG=quiet
GEN=(-m view_agent.envs._common.data_processing.generate_view_pairs --corpus scannet --profile paper
     --src_root "$SRC_HABITAT")
step() {
  case "$1" in
    rerender)
      URL=${RENDER_URL:-$(cat client_url.txt 2>/dev/null || echo http://127.0.0.1:8767)}
      x "$PY" -m view_agent.envs.scannet._common.data_processing.regen_viewsuite_habitat --stage base \
        --src-root "$SRC_OPEN3D" --scannet-root "$SCANNET_SCANS" --base-out "$SRC_HABITAT" --client-url "$URL" ;;
    walk_points)
      x "$PY" "$HERE/build_walk_points.py" "$SRC_HABITAT" "$SCANNET_WALK_POINTS" ;;
    pairs)
      x "$HPY" "${GEN[@]}" --out_root "$FIRST" --gpus "$GPUS" --workers "$WORKERS" ;;
    reoptions)
      [ -e "$CANON" ] || x cp -al "$FIRST" "$CANON"    # hard links: the stage replaces files by rename, never in place
      x "$HPY" "${GEN[@]}" --out_root "$CANON" --stage reoptions --gpus "$GPUS" --workers "${REOPT_WORKERS:-8}" ;;
    validate)
      x "$HPY" -m view_agent.envs.scannet._common.data_processing.validate_corpus --root "$CANON" --src_root "$SRC_HABITAT" \
        --canonical_options --render_sample "${RENDER_SAMPLE:--1}" --gpu "${GPUS%%,*}" --out "$CANON/validation.json"
      x "$PY" -m view_agent.envs._common.data_processing.option_bias_check --corpus "ours=$CANON" \
        --corpus "released=$SRC_HABITAT" --splits train,dev,test --max_rate 0.30 --out "$CANON/option_bias.json" \
        || echo "[option_bias] gate exceeded (expected: see README)" ;;
    *) echo "unknown step: $1" >&2; exit 2 ;;
  esac
}
[ "$DRY_RUN" = 1 ] && [ $# -eq 0 ] && set -- all
S=${1:?usage: run.sh [--dry-run] rerender|walk_points|pairs|reoptions|validate|all}
if [ "$S" = all ]; then for s in rerender walk_points pairs reoptions validate; do echo "== $s"; step "$s"; done
else step "$S"; fi
dry_run_end
