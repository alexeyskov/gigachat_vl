#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
py=${RESEARCH_PYTHON:-/tmp/research_benchmark_venv/bin/python}
case "${1:-}" in
    R3|R5)
        method=$1
        arms=(candidate parent control)
        if [[ "$method" == R5 ]]; then arms+=(content); fi
        for arm in "${arms[@]}"; do
            "$py" -u scripts/train_route_refinement.py "$method" "$arm"
            "$py" -u scripts/eval_route_refinement.py "$method" "$arm"
            if [[ "$method" == R5 ]]; then
                "$py" -u scripts/eval_route_refinement.py "$method" "$arm" --fresh-only
            fi
        done
        ;;
    verify)
        "$py" scripts/audit_route_refinement.py
        "$py" scripts/report_route_refinement.py
        ;;
    *)
        echo 'Usage: run_route_refinement.sh R3|R5|verify' >&2
        exit 2
        ;;
esac
