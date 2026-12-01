#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py="${BENCHMARK_PYTHON:-/tmp/research_benchmark_venv/bin/python}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
out=research_results/spatial_grounding_v2
mkdir -p "$out"
exec 9>"$out/.queue.lock"
flock -n 9 || exit 0
retry() {
    local attempt code
    for attempt in 1 2 3; do
        if "$@"; then return 0; else code=$?; fi
        printf 'Процесс завершился с кодом %s, попытка %s/3.\n' "$code" "$attempt" >&2
        if [[ $attempt -lt 3 ]]; then sleep 10; fi
    done
    return "$code"
}
[[ -s "$out/cache.json" ]] || "$py" scripts/cache_spatial_grounding.py
[[ -s "$out/protocol.json" ]] || "$py" scripts/prepare_spatial_grounding.py
for until in 8 256; do
    for method in R5 R2 R6; do
        if [[ ! -s "$out/$method/selection.json" ]]; then
            retry "$py" scripts/train_spatial_grounding.py --method "$method" --until "$until"
        fi
    done
done
for method in R5 R2 R6; do
    retry "$py" scripts/train_spatial_grounding.py --method "$method" --evaluate
done
"$py" scripts/report_spatial_grounding.py
