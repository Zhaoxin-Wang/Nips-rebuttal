#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/data/dzh/DualLoRA/rebuttal_20260725_rcp_cost_001
CODE="$ROOT/code"
SOURCE="$CODE/source"
RESULTS="$ROOT/results"
LOGS="$ROOT/logs"
PYTHON=/home/ps/micromamba/envs/dzh/bin/python
DATA=/mnt/data/dzh/DualLoRA/dataset
ADV_DATA=/mnt/data/dzh/DualLoRA/pgd20_cifar10_adversaries_epsilon8
INIT=/mnt/data/dzh/DualLoRA/checkpoints/clean_96_acc_vit.pth
TRAINING_SUMMARY=/mnt/data/dzh/DualLoRA/rebuttal_20260725_cost_benchmark_001/results/COST_BENCHMARK_SUMMARY.json

mkdir -p "$RESULTS" "$LOGS"

run_one() {
    local gpu="$1"
    local mode="$2"
    local repeat="$3"
    local run_name="${mode}_repeat${repeat}_gpu${gpu}"
    echo "[$(date --iso-8601=seconds)] START gpu=$gpu run=$run_name"
    CUDA_VISIBLE_DEVICES="$gpu" CONDA_PREFIX=/home/ps/micromamba/envs/dzh \
        "$PYTHON" -u "$CODE/rcp_cost_benchmark.py" \
        --mode "$mode" \
        --run-name "$run_name" \
        --output-root "$RESULTS" \
        --source-dir "$SOURCE" \
        --data-dir "$DATA" \
        --adv-data-dir "$ADV_DATA" \
        --init-checkpoint "$INIT" \
        --batch-size 128 \
        --workers 4 \
        --warmup-steps 10 \
        --measure-steps 30 \
        --attack-iters 20 \
        --epsilon 8 \
        --alpha 2 \
        --top-ratio 0.05 \
        --seed 42 \
        2>&1 | tee "$LOGS/${run_name}.log"
    local status="${PIPESTATUS[0]}"
    echo "[$(date --iso-8601=seconds)] END gpu=$gpu run=$run_name status=$status"
    return "$status"
}

export ROOT CODE SOURCE RESULTS LOGS PYTHON DATA ADV_DATA INIT TRAINING_SUMMARY
export -f run_one

run_one 0 precomputed 1 &
pid0=$!
run_one 1 precomputed 2 &
pid1=$!
run_one 2 precomputed 3 &
pid2=$!
wait "$pid0"
wait "$pid1"
wait "$pid2"

run_one 0 online 1 &
pid0=$!
run_one 1 online 2 &
pid1=$!
run_one 2 online 3 &
pid2=$!
wait "$pid0"
wait "$pid1"
wait "$pid2"

"$PYTHON" "$CODE/aggregate_rcp_cost.py" \
    --results-root "$RESULTS" \
    --training-summary "$TRAINING_SUMMARY" \
    --output "$RESULTS/RCP_COST_SUMMARY.json"
