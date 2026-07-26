#!/usr/bin/env bash

ROOT=/mnt/data/dzh/DualLoRA/rebuttal_20260725_night_001
CODE="$ROOT/code"
RESULTS="$ROOT/results"
LOGS="$ROOT/logs"
PYTHON=/home/ps/micromamba/envs/dzh/bin/python
DATA=/mnt/data/dzh/DualLoRA/dataset
INIT=/mnt/data/dzh/DualLoRA/checkpoints/clean_96_acc_vit.pth
ADV_MASK=/mnt/data/dzh/DualLoRA/important_robust_neurons_5percent_pgd.pth
CLEAN_MASK=/mnt/data/dzh/DualLoRA/important_clean_neurons.pth

run_one() {
    local gpu="$1"
    local selection="$2"
    local seed="$3"
    local run_name="$4"
    echo "[$(date --iso-8601=seconds)] START gpu=$gpu run=$run_name"
    CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" -u "$CODE/rebuttal_sparse_train.py" \
        --selection "$selection" \
        --seed "$seed" \
        --selection-seed 20260725 \
        --run-name "$run_name" \
        --output-root "$RESULTS" \
        --data-dir "$DATA" \
        --init-checkpoint "$INIT" \
        --adv-mask "$ADV_MASK" \
        --clean-mask "$CLEAN_MASK" \
        --epochs 40 \
        --batch-size 128 \
        --workers 8 \
        --lr 0.04 \
        --momentum 0.9 \
        --weight-decay 0.0001 \
        --grad-clip 1.0 \
        --epsilon 8 \
        --alpha 2 \
        --attack-iters 10 \
        --eval-iters 20 \
        --eval-restarts 1 \
        --eval-every 10 \
        --save-every 10 \
        --log-every 25 \
        2>&1 | tee "$LOGS/${run_name}.log"
    local status="${PIPESTATUS[0]}"
    echo "[$(date --iso-8601=seconds)] END gpu=$gpu run=$run_name status=$status"
    return "$status"
}
