#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/data/dzh/DualLoRA/rebuttal_20260725_rcp_cost_001
CODE="$ROOT/code"
RESULTS="$ROOT/results"
LOGS="$ROOT/logs"
PYTHON=/home/ps/micromamba/envs/dzh/bin/python
SOURCE="$CODE/source"
DATA=/mnt/data/dzh/DualLoRA/dataset
ADV_DATA=/mnt/data/dzh/DualLoRA/pgd20_cifar10_adversaries_epsilon8
INIT=/mnt/data/dzh/DualLoRA/checkpoints/clean_96_acc_vit.pth

cd "$CODE"
mkdir -p "$RESULTS" "$LOGS"

smoke_name="smoke_gate_$(date +%H%M%S)"
CUDA_VISIBLE_DEVICES=3 CONDA_PREFIX=/home/ps/micromamba/envs/dzh \
    "$PYTHON" -u "$CODE/rcp_cost_benchmark.py" \
    --mode online \
    --run-name "$smoke_name" \
    --output-root "$RESULTS" \
    --source-dir "$SOURCE" \
    --data-dir "$DATA" \
    --adv-data-dir "$ADV_DATA" \
    --init-checkpoint "$INIT" \
    --batch-size 128 \
    --workers 2 \
    --warmup-steps 1 \
    --measure-steps 2 \
    --attack-iters 2 \
    --epsilon 8 \
    --alpha 2 \
    --top-ratio 0.05 \
    --seed 42 \
    > "$LOGS/${smoke_name}.log" 2>&1

test -f "$RESULTS/$smoke_name/result.json"
echo "[$(date --iso-8601=seconds)] smoke passed: $smoke_name"

bash "$CODE/launch_rcp_cost.sh"
