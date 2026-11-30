#!/usr/bin/env bash
# Из корня gigachat_vl, с родительскими чекпойнтами и сохранённой публичной оценкой.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export BENCHMARK_PYTHON="${BENCHMARK_PYTHON:-/tmp/research_benchmark_venv/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
py="$BENCHMARK_PYTHON"
out=research_results/grounded_continuation_v1
mkdir -p "$out"
cp scripts/run_grounded_continuation.sh "$out/commands.sh"
gqa=datasets/research/raw/lmms-lab--GQA
graphs="$gqa/scene_graphs/sceneGraphs.zip"
mkdir -p "$gqa/scene_graphs"
if [[ ! -f "$graphs" ]]; then
    curl --fail --location --retry 5 --continue-at - -o "$graphs.part" https://downloads.cs.stanford.edu/nlp/data/gqa/sceneGraphs.zip
    echo "59f6a3f6ac5227bac6cc615508e542dd546e309c7dbbdb666de05e42d7c51989  $graphs.part" | sha256sum -c -
    mv "$graphs.part" "$graphs"
fi
echo "59f6a3f6ac5227bac6cc615508e542dd546e309c7dbbdb666de05e42d7c51989  $graphs" | sha256sum -c -
echo "c87d87e2403994e600f43c758410904df39381e257222ee9709159ade6a5f6dd  $gqa/train_balanced_images/train-00000-of-00021.parquet" | sha256sum -c -
echo "3643608e61ce3b94812decb37d50a0dea3b6b771bfa08ffc8fd93b187da57399  $gqa/train_balanced_instructions/train-00000-of-00001.parquet" | sha256sum -c -
[[ -s "$out/data_manifest.json" ]] || "$py" -u scripts/prepare_grounded_continuation.py
"$py" -u scripts/cache_grounded_continuation.py
[[ -s "$out/old_projector_audit.json" ]] || "$py" -u scripts/diagnose_grounded_continuation.py
for method in R6 R5 R2; do
    [[ -s "$out/$method/training_complete.json" ]] || "$py" -u scripts/train_grounded_continuation.py --method "$method"
done
[[ -s "$out/concept_data.json" ]] || "$py" -u scripts/prepare_visual_concepts.py
bash scripts/run_grounded_continuation_queue.sh
"$py" scripts/report_grounded_continuation.py
