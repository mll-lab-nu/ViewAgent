#!/usr/bin/env bash
# Success-threshold calibration study (paper App. A.4 / Table 10): prepare it, then score the annotators' files.
#
#   bash examples/build_data_scannet/threshold_calibration/run.sh sample     rollouts + renders -> STUDY
#   bash examples/build_data_scannet/threshold_calibration/run.sh page       STUDY/annotate.html (send it to annotators)
#   bash examples/build_data_scannet/threshold_calibration/run.sh analyze <same_place_*.json ...>   Table 10
#   --dry-run before the step prints its commands (default: all three) and checks that their code exists; runs nothing.
# Settings: STUDY (study directory), GEMINI_DUMP and GPT_DUMP (IVP test dumps of the two API models), SCANNET_IVP_CORPUS
# (corpus the dumps ran on; default data/scannet), RENDER_URL (default client_url.txt), PY (the repo env).
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
HERE=$REPO/examples/build_data_scannet/threshold_calibration
cd "$REPO"
. "$REPO/scripts/dry_run.sh"; dry_run_init "$@"; set -- ${DRY_ARGS[@]+"${DRY_ARGS[@]}"}
export PYTHONPATH="$REPO:$REPO/VAGEN${PYTHONPATH:+:$PYTHONPATH}"
PY=${PY:-python3}
[ "$DRY_RUN" = 1 ] && : "${STUDY:=<STUDY>}" "${GEMINI_DUMP:=<GEMINI_DUMP>}" "${GPT_DUMP:=<GPT_DUMP>}"
STUDY=${STUDY:?STUDY=<study directory>}
step() {
  case "$1" in
    sample)
      URL=${RENDER_URL:-$(cat client_url.txt 2>/dev/null || echo http://127.0.0.1:10100)}
      x "$PY" "$HERE/sample.py" --dump "gemini-3.1-pro=${GEMINI_DUMP:?}" --dump "gpt-5.1=${GPT_DUMP:?}" \
        --corpus "${SCANNET_IVP_CORPUS:-$REPO/data/scannet}" --render_url "$URL" --out "$STUDY" ;;
    page)
      x "$PY" "$HERE/build_page.py" "$STUDY" ;;
    analyze)
      shift
      x "$PY" "$HERE/analyze.py" "$STUDY" "$@" ;;
    *) echo "unknown step: $1" >&2; exit 2 ;;
  esac
}
if [ "$DRY_RUN" = 1 ] && [ $# -eq 0 ]; then
  for s in sample page analyze; do echo "== $s"; step "$s"; done
else
  step "${1:?usage: run.sh [--dry-run] sample|page|analyze <files>}" "${@:2}"
fi
dry_run_end
