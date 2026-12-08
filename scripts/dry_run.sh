# --dry-run for the step scripts of examples/ (sourced, not run). With --dry-run as the first argument, every command a
# step would run is printed with its settings resolved, and the repository code it calls (python -m view_agent.*
# modules, .py / .sh scripts under the repo) is checked to exist. Nothing runs: no data, model, GPU or service is needed.
#
#   REPO=<repo root>; . "$REPO/scripts/dry_run.sh"; dry_run_init "$@"; set -- ${DRY_ARGS[@]+"${DRY_ARGS[@]}"}
#   x <command ...>               runs the command, or prints and checks it under --dry-run
#   xo <file> <command ...>       the same with stdout redirected to <file>
#   dry_run_end                   under --dry-run: exit 0 if all code exists, 1 otherwise
DRY_RUN=0; DRY_MISSING=0; DRY_ARGS=()

dry_run_init() {
  if [ "${1:-}" = --dry-run ]; then DRY_RUN=1; shift; echo "[dry-run] commands only, nothing runs"; fi
  DRY_ARGS=("$@")
}

_dry_check() {   # the repository code a command calls must exist
  local a prev="" f
  for a in "$@"; do
    if [ "$prev" = -m ]; then
      f=${a//.//}
      [ -f "$REPO/$f.py" ] || [ -f "$REPO/$f/__main__.py" ] || [[ "$a" != view_agent.* ]] \
        || { echo "  [dry-run] MISSING module $a" >&2; DRY_MISSING=1; }
    elif [[ ( "$a" == *.py || "$a" == *.sh ) && "$a" != -* ]]; then
      f=$a; [[ "$f" = /* ]] || f=$REPO/$f
      if [[ "$f" == "$REPO"/* ]] && [ ! -f "$f" ]; then echo "  [dry-run] MISSING script $a" >&2; DRY_MISSING=1; fi
    fi
    prev=$a
  done
}

x() {
  if [ "$DRY_RUN" != 1 ]; then "$@"; return; fi
  printf '  $'; printf ' %q' "$@"; printf '\n'
  _dry_check "$@"
}

xo() {
  local out=$1; shift
  if [ "$DRY_RUN" != 1 ]; then "$@" > "$out"; return; fi
  printf '  $'; printf ' %q' "$@"; printf ' > %q\n' "$out"
  _dry_check "$@"
}

dry_run_end() {
  [ "$DRY_RUN" = 1 ] || return 0
  if [ "$DRY_MISSING" = 0 ]; then echo "[dry-run] ok"; exit 0; fi
  echo "[dry-run] code above is missing" >&2; exit 1
}
