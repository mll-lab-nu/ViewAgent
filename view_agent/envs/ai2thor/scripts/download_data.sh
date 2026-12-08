#!/usr/bin/env bash
# AI2-THOR data for ViewAgent.
#
#   bash download_data.sh client                 # P2V / V2P / IVP tasks + pre-rendered views (default)
#   bash download_data.sh service [SCENES] [GPU] # pre-fetch the AI2-THOR scene assets (all scenes, auto GPU)
#   bash download_data.sh all
#
# AI2-THOR ships its own CloudRendering build and caches it under ~/.ai2thor, so the
# service side is a warm-up rather than a tarball: the first render of every scene would
# otherwise pay for the download.
#
# The corpus (MLL-Lab/ViewSuite-AI2-THOR, with its views) ends up in $VIEWAGENT_ROOT/data/ai2thor (the default
# AI2THOR_CORPUS): a link to the downloaded package's corpus/ folder.
set -euo pipefail
_ENV_FILE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && git rev-parse --show-toplevel 2>/dev/null || echo "${VIEWAGENT_ROOT:-.}")/.env"
[ -f "$_ENV_FILE" ] && source "$_ENV_FILE"
: "${VIEWAGENT_ROOT:?set VIEWAGENT_ROOT to the repo root, e.g. export VIEWAGENT_ROOT=/path/to/ViewAgent}"
PY="${PY:-python}"
WHAT="${1:-client}"

fetch() {  # the package's corpus.tar.gz -> data/ViewSuite-AI2-THOR/corpus, checked against its SHA256SUMS
    "$PY" -m view_agent.utils.download_targz_hf \
        --repo=MLL-Lab/ViewSuite-AI2-THOR --files=corpus.tar.gz --out="$VIEWAGENT_ROOT/data/ViewSuite-AI2-THOR"
    (cd "$VIEWAGENT_ROOT/data/ViewSuite-AI2-THOR/corpus" && sha256sum -c --quiet SHA256SUMS) || {
        echo "download incomplete or damaged (re-run to resume)" >&2; exit 1; }
    if [ -e "$VIEWAGENT_ROOT/data/ai2thor" ] && [ ! -L "$VIEWAGENT_ROOT/data/ai2thor" ]; then
        echo "$VIEWAGENT_ROOT/data/ai2thor exists and is not a link (a corpus you built?): move it, then re-run" >&2; exit 2
    fi
    ln -sfn ViewSuite-AI2-THOR/corpus "$VIEWAGENT_ROOT/data/ai2thor"
    echo "corpus: $VIEWAGENT_ROOT/data/ai2thor -> $VIEWAGENT_ROOT/data/ViewSuite-AI2-THOR/corpus"
}
prefetch() {  # prefetch [SCENES] [GPU]
    local args=(--scenes="${1:-all}")
    [ -n "${2:-}" ] && args+=(--gpu="$2")
    "$PY" -m view_agent.envs.ai2thor._common.pre_download_scenes "${args[@]}"
}

case "$WHAT" in
    client)   fetch ;;
    service)  prefetch "${2:-all}" "${3:-}" ;;
    all)      fetch; prefetch all "" ;;
    *) echo "usage: $0 [client|service [SCENES] [GPU]|all]" >&2; exit 2 ;;
esac
