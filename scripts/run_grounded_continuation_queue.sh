#!/usr/bin/env bash
set -euo pipefail
py="${BENCHMARK_PYTHON:-/tmp/research_benchmark_venv/bin/python}"
out=research_results/grounded_continuation_v1
if [[ ! -s "$out/semantic_training.json" ]]; then
    "$py" -u scripts/fit_visual_concepts.py
fi
if [[ ! -s "$out/scene_choices.json" ]]; then
    "$py" -u scripts/train_semantic_continuation.py --prepare
fi
for method in R6 R5 R2; do
    if [[ ! -s "$out/$method/selection.json" ]]; then
        "$py" -u scripts/train_semantic_continuation.py --method "$method"
    fi
done
for method in R6 R5 R2; do
    "$py" -u scripts/eval_grounded_continuation.py --method "$method"
done
