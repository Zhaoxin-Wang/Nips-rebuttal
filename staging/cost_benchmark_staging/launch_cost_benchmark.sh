#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/data/dzh/DualLoRA/rebuttal_20260725_cost_benchmark_001
CODE="$ROOT/code"
RESULTS="$ROOT/results"
LOGS="$ROOT/logs"
PYTHON=/home/ps/micromamba/envs/dzh/bin/python
SOURCE="$CODE/source"
DATA=/mnt/data/dzh/DualLoRA/dataset
INIT=/mnt/data/dzh/DualLoRA/checkpoints/clean_96_acc_vit.pth
ADV_MASK=/mnt/data/dzh/DualLoRA/important_robust_neurons_5percent_pgd.pth

mkdir -p "$RESULTS" "$LOGS"

run_one() {
    local gpu="$1"
    local mode="$2"
    local repeat="$3"
    local run_name="${mode}_repeat${repeat}_gpu${gpu}"
    echo "[$(date --iso-8601=seconds)] START gpu=$gpu run=$run_name"
    CUDA_VISIBLE_DEVICES="$gpu" CONDA_PREFIX=/home/ps/micromamba/envs/dzh \
        "$PYTHON" -u "$CODE/cost_benchmark.py" \
        --mode "$mode" \
        --run-name "$run_name" \
        --output-root "$RESULTS" \
        --source-dir "$SOURCE" \
        --data-dir "$DATA" \
        --init-checkpoint "$INIT" \
        --adv-mask "$ADV_MASK" \
        --batch-size 128 \
        --workers 4 \
        --warmup-steps 10 \
        --measure-steps 30 \
        --epochs 40 \
        --attack-iters 10 \
        --epsilon 8 \
        --alpha 2 \
        --lr 0.001 \
        --weight-decay 0.0001 \
        --grad-clip 1.0 \
        --seed 42 \
        2>&1 | tee "$LOGS/${run_name}.log"
    local status="${PIPESTATUS[0]}"
    echo "[$(date --iso-8601=seconds)] END gpu=$gpu run=$run_name status=$status"
    return "$status"
}

export ROOT CODE RESULTS LOGS PYTHON SOURCE DATA INIT ADV_MASK
export -f run_one

launch_sequence() {
    local gpu="$1"
    shift
    local repeat=1
    local mode
    for mode in "$@"; do
        run_one "$gpu" "$mode" "$repeat"
        repeat=$((repeat + 1))
    done
}

launch_sequence 0 saft lora full &
pid0=$!
launch_sequence 1 lora full saft &
pid1=$!
launch_sequence 2 full saft lora &
pid2=$!

wait "$pid0"
wait "$pid1"
wait "$pid2"

"$PYTHON" "$CODE/aggregate_cost_benchmark.py" \
    --results-root "$RESULTS" \
    --output "$RESULTS/COST_BENCHMARK_SUMMARY.json"
