#!/usr/bin/env bash
# Run one RL stage's trainer (tee'd to its log) and stop it early when ckpt_keeper asks (rl.sh).
#
#   early_stop_run.sh <request json> <checkpoint tracker> <log> -- <trainer command ...>
#
# ckpt_keeper writes the request (<stage>/EARLY_STOP.json, "stop_after_step": S) when the dev-subset
# metric has not improved for final_rl.plateau_patience_steps (final RL only). This script then waits
# until the tracker (verl's latest_checkpointed_iteration.txt) reaches S -- the validated step's
# checkpoint is complete, so the keeper can still keep it -- or EARLY_STOP_CKPT_WAIT_S (1200 s), and
# terminates the trainer's whole process tree (Ray driver, raylet/GCS, workers, SGLang servers):
# SIGTERM, then SIGKILL after EARLY_STOP_GRACE_S (60 s). Exit code: 0 after an early stop, else the
# trainer's own. Without a request it only waits for the trainer.
#
# Startup retry: SGLang picks its TCPStore/NCCL port (HTTP port + 100..1000) inside the kernel's
# ephemeral range and binds it seconds after checking it is free, so an outgoing connection made in
# between (Ray starts hundreds of them at that moment) can take it -> "EADDRINUSE" and the stage
# fails before doing anything. When the trainer exits non-zero, this attempt's log shows such a port
# clash and it has not logged any step (no validation, no training, nothing recorded), the trainer is
# relaunched, at most RL_START_RETRIES (2) times, once the failed attempt's Ray head processes have
# exited (up to RL_START_RETRY_WAIT_S, 180 s) plus RL_START_RETRY_SLEEP_S (30 s). Any other failure
# returns the trainer's exit code as before.
set -uo pipefail
REQ=$1; TRACK=$2; LOG=$3; shift 3
[ "${1:-}" = "--" ] && shift
POLL=${EARLY_STOP_POLL_S:-10}; CKPT_WAIT=${EARLY_STOP_CKPT_WAIT_S:-1200}; GRACE=${EARLY_STOP_GRACE_S:-60}
RETRIES=${RL_START_RETRIES:-2}; RETRY_WAIT=${RL_START_RETRY_WAIT_S:-180}; RETRY_SLEEP=${RL_START_RETRY_SLEEP_S:-30}

say() { echo "[early_stop_run $(date '+%F %T')] $*" | tee -a "$LOG"; }
tracked() { local v; v=$(cat "$TRACK" 2>/dev/null); [[ "$v" =~ ^[0-9]+$ ]] && echo "$v" || echo -1; }
tree() {   # $1 and all its descendants
  local p out="$1"
  for p in $(pgrep -P "$1" 2>/dev/null); do out+=" $(tree "$p")"; done
  echo "$out"
}
ray_heads() { pgrep -u "$(id -u)" -f 'raylet|gcs_server' 2>/dev/null | sort; }
# $1 = log size before the attempt: did this attempt fail on a port clash before logging any step?
startup_port_clash() {
  grep -aqE 'EADDRINUSE|Address already in use' < <(tail -c +"$(( $1 + 1 ))" "$LOG" 2>/dev/null) || return 1
  grep -aqE 'step:[0-9]+ - ' < <(tail -c +"$(( $1 + 1 ))" "$LOG" 2>/dev/null) && return 1
  return 0
}

attempt=0
while :; do
  OFF=$(stat -c %s "$LOG" 2>/dev/null || echo 0)
  HEADS_BEFORE=$(ray_heads)
  "$@" > >(tee -a "$LOG") 2>&1 &
  PID=$!

  while kill -0 "$PID" 2>/dev/null; do
    if [ -f "$REQ" ]; then
      S=$(sed -n 's/.*"stop_after_step": *\([0-9][0-9]*\).*/\1/p' "$REQ" | head -1); S=${S:-0}
      say "early stop requested: $(tr -d '\n' < "$REQ" | tr -s ' ' | head -c 600)"
      waited=0
      while kill -0 "$PID" 2>/dev/null && [ "$(tracked)" -lt "$S" ] && [ "$waited" -lt "$CKPT_WAIT" ]; do
        sleep "$POLL"; waited=$((waited + POLL))
      done
      if kill -0 "$PID" 2>/dev/null; then
        PIDS=$(tree "$PID")
        say "checkpoints saved through step $(tracked) (requested $S): stopping the trainer ($(wc -w <<<"$PIDS") processes)"
        kill -TERM $PIDS 2>/dev/null
        for _ in $(seq 1 "$GRACE"); do
          alive=0; for p in $PIDS; do kill -0 "$p" 2>/dev/null && { alive=1; break; }; done
          [ "$alive" = 0 ] && break; sleep 1
        done
        kill -KILL $PIDS 2>/dev/null
      fi
      wait "$PID" 2>/dev/null
      say "early stop done: the stage ends here (exit 0)"
      sleep 1                                   # let tee flush
      exit 0
    fi
    sleep "$POLL"
  done
  wait "$PID"; code=$?
  sleep 1                                       # let tee flush

  if [ "$code" -ne 0 ] && [ "$attempt" -lt "$RETRIES" ] && startup_port_clash "$OFF"; then
    attempt=$((attempt + 1))
    say "trainer exited $code at startup on a port clash (EADDRINUSE) before any step: relaunching ($attempt/$RETRIES)"
    waited=0; left=""
    while [ "$waited" -lt "$RETRY_WAIT" ]; do
      left=$(comm -13 <(echo "$HEADS_BEFORE") <(ray_heads) | tr '\n' ' ')
      [ -z "${left// /}" ] && break
      sleep 5; waited=$((waited + 5))
    done
    [ -n "${left// /}" ] && say "Ray head processes of the failed attempt still alive after ${RETRY_WAIT}s (pids $left); relaunching anyway"
    sleep "$RETRY_SLEEP"
    continue
  fi
  exit "$code"
done
