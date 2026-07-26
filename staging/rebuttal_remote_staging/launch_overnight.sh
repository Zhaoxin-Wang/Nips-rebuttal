#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/data/dzh/DualLoRA/rebuttal_20260725_night_001
CODE="$ROOT/code"
RESULTS="$ROOT/results"
LOGS="$ROOT/logs"
PYTHON=/home/ps/micromamba/envs/dzh/bin/python
DATA=/mnt/data/dzh/DualLoRA/dataset
INIT=/mnt/data/dzh/DualLoRA/checkpoints/clean_96_acc_vit.pth
ADV_MASK=/mnt/data/dzh/DualLoRA/important_robust_neurons_5percent_pgd.pth
CLEAN_MASK=/mnt/data/dzh/DualLoRA/important_clean_neurons.pth

mkdir -p "$RESULTS" "$LOGS"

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

launch_chain() {
    local gpu="$1"
    local first_selection="$2"
    local first_seed="$3"
    local first_name="$4"
    local second_seed="$5"
    local second_name="$6"
    local session="n23359_g${gpu}"
    if tmux has-session -t "$session" 2>/dev/null; then
        echo "Refusing to replace existing tmux session: $session" >&2
        return 1
    fi
    tmux new-session -d -s "$session" \
        "cd '$CODE'; source '$CODE/overnight_functions.sh'; set +e; run_one '$gpu' '$first_selection' '$first_seed' '$first_name'; run_one '$gpu' adv '$second_seed' '$second_name'"
    echo "launched $session: $first_name -> $second_name"
}

export ROOT CODE RESULTS LOGS PYTHON DATA INIT ADV_MASK CLEAN_MASK
export -f run_one

launch_chain 0 adv       42 adv_seed42       113 adv_seed113
launch_chain 1 clean     42 clean_seed42     456 adv_seed456
launch_chain 2 magnitude 42 magnitude_seed42 777 adv_seed777
launch_chain 3 random    42 random_seed42    130 adv_seed130

tmux list-sessions -F '#{session_name} #{session_created_string}' | grep '^n23359_g'
