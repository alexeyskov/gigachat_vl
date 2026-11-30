#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
py="${BENCHMARK_PYTHON:-/tmp/research_benchmark_venv/bin/python}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
out=research_results/direct_grounding_v1
[[ -s "$out/protocol.json" ]] || HF_HUB_OFFLINE=0 "$py" -u scripts/prepare_direct_grounding.py
cp scripts/run_direct_grounding.sh "$out/commands.sh"
"$py" -u scripts/eval_direct_grounding.py --cache
for method in R6 R5 R2; do
    mkdir -p "$out/$method"
    (
        flock -x 9
        [[ -s "$out/$method/teacher.json" ]] || "$py" -u scripts/train_direct_grounding.py --teacher --method "$method"
        [[ -s "$out/$method/selection.json" ]] || "$py" -u scripts/train_direct_grounding.py --method "$method"
    ) 9>"$out/$method/.training.lock"
done
for method in R6 R5 R2; do
    [[ -s "$out/$method/public/detection_test64/text_only/summary.json" ]] || "$py" -u scripts/eval_direct_grounding.py --method "$method"
done
"$py" -u scripts/report_direct_grounding.py
