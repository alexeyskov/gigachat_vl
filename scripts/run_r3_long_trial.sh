#!/usr/bin/env bash
# Durable local campaign. All deadlines are read from the frozen, shared budget.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=${R3_PYTHON:-/tmp/research_benchmark_venv/bin/python}
study=research_results/continuations/r3_long_grounding_v1
logdir=logs/research/r3_long_grounding_v1
mkdir -p "$logdir" runs/research/r3_long_grounding_v1
exec 9>runs/research/r3_long_grounding_v1/.supervisor.lock
flock -n 9 || exit 0
"$PY" -u scripts/r3_long_trial.py data >>"$logdir/data.log" 2>&1
remaining() {
    "$PY" -c 'import json,sys,time; print(max(0,int(json.load(open(sys.argv[1]))[sys.argv[2]]-time.time())))' "$study/budget.json" "$1"
}
run_phase() {
    local phase=$1 limit=$2 tries=0 code=0 secs
    while (( tries < 3 )); do
        secs=$(remaining "$limit")
        (( secs > 10 )) || return 124
        if timeout --kill-after=8s "${secs}s" "$PY" -u scripts/r3_long_trial.py "$phase" >>"$logdir/$phase.log" 2>&1; then return 0; else code=$?; fi
        (( code != 124 && code != 137 )) || return "$code"
        tries=$((tries+1))
        echo "$(date -u) $phase exited $code on attempt $tries" >&2
        sleep 5
    done
    return "$code"
}
run_phase train deadline
run_phase finalist deadline
# Complete the donor control if its independent warm-start worker was interrupted.
run_phase transfer deadline
if (( $(remaining extra_end) > 900 )); then
    run_phase runner_up extra_end || echo "$(date -u) secondary evaluation stopped; keeping completed datasets" >&2
fi
"$PY" scripts/report_r3_long_trial.py --final
