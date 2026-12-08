#!/usr/bin/env bash
# Shared supervisor for the ViewAgent render services (ScanNet, Habitat-GS, AI2-THOR).
#
# Sourced by view_agent/envs/<corpus>/scripts/launch_service.sh, which sets
#   SERVICE_MODULE   python -m target that starts the FastAPI service
#   SERVICE_ARGS     array of CLI args for that module
#   PY_BIN           interpreter to run it with
#   PORT             port the service binds
# and then calls `supervise`. Everything here is corpus-agnostic:
#
# - restarts the service every RESTART_INTERVAL seconds (render workers leak slowly);
# - runs each generation in its own process group and reaps the whole group on restart
#   and on exit, so no worker survives as an orphan holding a GPU context;
# - refuses to run twice on the same port (a second supervisor would SIGKILL the first
#   generation and then the two would reap each other forever);
# - pins BLAS/OMP threads per worker so N workers do not spawn N*cores threads.
#
# Environment knobs (all optional):
#   HOST=0.0.0.0             bind address ("::" also accepts IPv6)
#   SSL_KEYFILE/SSL_CERTFILE serve HTTPS (a self-signed pair works; clients then need
#                            RENDER_TLS_NO_VERIFY=1)
#   UNIFIED_MAX_INFLIGHT=256 UNIFIED_ADMIT_TIMEOUT=2.0 UNIFIED_RENDER_TIMEOUT=120.0
#   LOG_LEVEL=info
#   RUN_DIR                  where logs go (default ./render_service_<PORT>_<timestamp>)

# No errexit here, and it is switched OFF even if the sourcing script set it: the
# supervisor probes dead processes on purpose (awk on a vanished /proc entry, kill -0 on a
# gone group) and every one of those is a normal non-zero result, not an error.
set -uo pipefail
_ENV_FILE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && git rev-parse --show-toplevel 2>/dev/null || echo "${VIEWAGENT_ROOT:-.}")/.env"
# .env supplies defaults; anything the caller already exported wins. Sourcing it
# plainly would overwrite them, which silently starts a service with the wrong
# interpreter when two services share this script and need different ones.
if [ -f "$_ENV_FILE" ]; then
    while IFS= read -r _line; do
        case "$_line" in ''|\#*) continue;; *=*) ;; *) continue;; esac
        _key=${_line%%=*}
        _key=${_key#export }
        _key=${_key// /}
        [ -z "${!_key+x}" ] && export "$_key=$(eval echo "${_line#*=}")"
    done < "$_ENV_FILE"
fi
set +e
: "${VIEWAGENT_ROOT:?set VIEWAGENT_ROOT to the repo root, e.g. export VIEWAGENT_ROOT=/path/to/ViewAgent}"

HOST=${HOST:-0.0.0.0}
SSL_KEYFILE=${SSL_KEYFILE:-}
SSL_CERTFILE=${SSL_CERTFILE:-}
LOG_LEVEL=${LOG_LEVEL:-info}
export UNIFIED_MAX_INFLIGHT=${UNIFIED_MAX_INFLIGHT:-256}
export UNIFIED_ADMIT_TIMEOUT=${UNIFIED_ADMIT_TIMEOUT:-2.0}
export UNIFIED_RENDER_TIMEOUT=${UNIFIED_RENDER_TIMEOUT:-120.0}
export UNIFIED_GPU_BINDING_STRATEGY=${UNIFIED_GPU_BINDING_STRATEGY:-shared}
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/tmp/runtime-$(id -u)}
mkdir -p "$XDG_RUNTIME_DIR"
# Every worker slot costs the parent a handful of pipes and the GPU driver a few fds per
# worker; 192 workers blow through the 1024 default (OSError: Too many open files).
ulimit -n 1048576 2>/dev/null || ulimit -n "$(ulimit -Hn)" 2>/dev/null || true
# The service interpreter is the corpus's own conda env; install_env.sh installs
# view_agent into it, so no PYTHONPATH is needed.

# ---- threads per worker -------------------------------------------------------------
set_thread_env() {  # set_thread_env MAX_WORKERS OMP_CAP
    local cores per_worker
    cores=$(nproc)
    per_worker=$((cores / $1))
    ((per_worker < 1)) && per_worker=1
    ((per_worker > $2)) && per_worker=$2
    export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
           PYTORCH_NUM_THREADS=1 OMP_NUM_THREADS=$per_worker
}

# ---- one generation ---------------------------------------------------------------------
service_cmd() {  # prints nothing; fills the global array CMD from SERVICE_MODULE / SERVICE_ARGS / PY_BIN
    CMD=("$PY_BIN" -m "$SERVICE_MODULE" "${SERVICE_ARGS[@]}" --host="$HOST" --log_level="$LOG_LEVEL")
    [ -n "$SSL_KEYFILE" ] && CMD+=(--ssl_keyfile="$SSL_KEYFILE")
    [ -n "$SSL_CERTFILE" ] && CMD+=(--ssl_certfile="$SSL_CERTFILE")
    return 0
}

# ---- supervisor -------------------------------------------------------------------------
supervise() {  # supervise RESTART_INTERVAL
    local T="$1"
    local run_dir="${RUN_DIR:-$PWD/render_service_${PORT}_$(date +%Y%m%d_%H%M%S)}"
    mkdir -p "$run_dir"
    local sup_log="$run_dir/supervisor.log"

    # Survives supervisor death so a later run can still clean up leaked worker groups.
    # Per-user and per-port: a world-writable path would let another local user
    # pre-create the file and inject a PGID.
    umask 077
    local pgid_file="${PGID_FILE:-${XDG_RUNTIME_DIR}/render_service_pgids_$(id -u)_${PORT}.txt}"
    mkdir -p "$(dirname "$pgid_file")" 2>/dev/null || true
    touch "$pgid_file" 2>/dev/null || true
    # NB: a bare `exec N>file 2>/dev/null` would redirect the SHELL's stderr for good.
    exec 9>"${pgid_file}.lock"
    if ! flock -n 9 2>/dev/null; then
        echo "FATAL: another supervisor already owns port ${PORT} (lock: ${pgid_file}.lock)" >&2
        exit 1
    fi

    log() { echo "[$(date)] $*" | tee -a "$sup_log"; }

    record_pgid() {  # "PGID STARTTIME": the start time pins the record to one process (PIDs recycle)
        local pg="$1" st actual
        case "$pg" in ''|*[!0-9]*) return 0 ;; esac
        [ "$pg" -gt 1 ] 2>/dev/null || return 0
        actual=$(awk '{print $5}' "/proc/$pg/stat" 2>/dev/null || true)
        [ "$actual" = "$pg" ] || { log "Not recording $pg: not a process-group leader"; return 0; }
        st=$(awk '{print $22}' "/proc/$pg/stat" 2>/dev/null || true)
        [ -n "$st" ] && echo "$pg $st" >> "$pgid_file" 2>/dev/null
        return 0
    }
    reap_orphans() {
        local pg st now_st reaped=0 mypg
        mypg=$(ps -o pgid= -p $$ 2>/dev/null | tr -d ' ')
        while read -r pg st _; do
            # kill -0 -$pg alone is NOT a sufficient guard: "0" is our own group and
            # "1" is every process this user owns, including the training job.
            case "$pg" in ''|*[!0-9]*) continue ;; esac
            [ "$pg" -gt 1 ] 2>/dev/null || continue
            [ "$pg" = "$mypg" ] && continue
            now_st=$(awk '{print $22}' "/proc/$pg/stat" 2>/dev/null || true)
            [ -n "$now_st" ] || continue
            [ "$now_st" = "$st" ] || continue
            kill -0 "-$pg" 2>/dev/null || continue
            log "Reaping orphaned render process group $pg"
            kill -KILL "-$pg" 2>/dev/null || true
            reaped=1
        done < <(cat "$pgid_file" 2>/dev/null)
        : > "$pgid_file" 2>/dev/null || log "WARNING: cannot write $pgid_file; orphans will leak"
        [ "$reaped" = 1 ] && sleep 2
        return 0
    }
    kill_group() {
        local sig="$1" pgid="$2"
        if [ -n "$pgid" ] && kill -0 "-$pgid" 2>/dev/null; then
            kill "$sig" "-$pgid" 2>/dev/null || true
        fi
    }
    local current_pgid=""
    cleanup_and_exit() {
        trap '' INT TERM
        if [ -n "$current_pgid" ]; then
            log "Cleaning up service PGID=${current_pgid}"
            kill_group -TERM "$current_pgid"; sleep 2; kill_group -KILL "$current_pgid"
        fi
        reap_orphans
        exit 0
    }
    trap cleanup_and_exit INT TERM

    echo $$ > "$run_dir/supervisor.pid"   # `kill -TERM $(cat .../supervisor.pid)` stops service + workers
    log "Supervisor started (interval=${T}s PORT=${PORT} module=${SERVICE_MODULE} args=${SERVICE_ARGS[*]})"
    log "Run directory: ${run_dir}"
    reap_orphans

    local count=0
    while true; do
        count=$((count + 1))
        local svc_log="$run_dir/service_${count}.log"
        service_cmd
        setsid "${CMD[@]}" >> "$svc_log" 2>&1 &
        local child=$!
        local pgid
        pgid=$(ps -o pgid= -p "$child" 2>/dev/null | tr -d ' ')
        pgid=${pgid:-$child}
        current_pgid="$pgid"
        record_pgid "$pgid"
        log "Service #${count} started PID=${child} PGID=${pgid} log=${svc_log}"

        local secs=0
        while [ "$secs" -lt "$T" ]; do
            if ! kill -0 "$child" 2>/dev/null; then
                log "Service #${count} exited early (runtime=${secs}s)"; break
            fi
            sleep 1; secs=$((secs + 1))
        done
        if kill -0 "$child" 2>/dev/null; then
            log "Timeout (${T}s), restarting service #${count}"
            kill_group -TERM "$pgid"; sleep 10
            kill -0 "$child" 2>/dev/null && kill_group -KILL "$pgid"
        elif [ "$secs" -lt 30 ]; then
            # A crash at startup is a configuration problem; do not spin on it.
            log "Service #${count} died within ${secs}s; backing off 30s (see ${svc_log})"
            sleep 30
        fi
        reap_orphans
        current_pgid=""
    done
}
