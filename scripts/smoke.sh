#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root="${1:-outputs/smoke}"
manifest="$root/data/manifest.json"
python3 src/data_prep.py --smoke --root "$root" --output "$manifest"
for dataset in fashion_mnist food101 imagenette; do
    for family in pixel shallow cnn transformer; do
        run="$root/outputs/runs/$dataset/$family/smoke"
        python3 experiments/smoke_predict.py --root "$root" --manifest "$manifest" \
            --dataset "$dataset" --family "$family" --output-dir "$run"
        python3 src/evaluate.py --manifest "$manifest" --pred "$run/pred.json" --output-dir "$run"
    done
done
