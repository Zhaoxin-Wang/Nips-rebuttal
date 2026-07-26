#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/data/dzh/DualLoRA
RUN_ROOT="$ROOT/rebuttal_20260725_q4_intervention_001"
CODE_ROOT="$ROOT/rebuttal_20260725_night_001/code"
PYTHON=/home/ps/micromamba/envs/dzh/bin/python
SCRIPT="$RUN_ROOT/code/q4_intervention_eval.py"
CHECKPOINT="$ROOT/trained_models/main_experiment/Few_Neurons_cifar10_AT_ckpt"
RCP_MASK="$ROOT/important_robust_neurons_5percent_pgd.pth"
MAG_MANIFEST="$ROOT/rebuttal_20260725_night_001/results/magnitude_seed42/manifest.json"
RANDOM_MANIFEST="$ROOT/rebuttal_20260725_night_001/results/random_seed42/manifest.json"
DATA="$ROOT/dataset"
RESULTS="$RUN_ROOT/results"
LOGS="$RUN_ROOT/logs"

mkdir -p "$RESULTS" "$LOGS"

for item in "0 baseline" "1 rcp" "2 magnitude" "3 random"; do
    read -r gpu condition <<<"$item"
    session="n23359_q4_${condition}"
    if tmux has-session -t "$session" 2>/dev/null; then
        echo "Refusing to replace existing session $session" >&2
        exit 1
    fi
    command="cd '$CODE_ROOT' && CONDA_PREFIX=/home/ps/micromamba/envs/dzh PYTHONPATH='$CODE_ROOT' CUDA_VISIBLE_DEVICES='$gpu' '$PYTHON' -u '$SCRIPT' \
--condition '$condition' \
--checkpoint '$CHECKPOINT' \
--rcp-mask '$RCP_MASK' \
--magnitude-manifest '$MAG_MANIFEST' \
--random-manifest '$RANDOM_MANIFEST' \
--data-dir '$DATA' \
--output-root '$RESULTS' \
--seed 42 \
--batch-size 128 \
--workers 4 \
--epsilon 8 \
--alpha 2 \
--pgd-iters 20 \
--restarts 1 \
--progress-every 10 \
2>&1 | tee '$LOGS/${condition}.log'"
    tmux new-session -d -s "$session" "$command"
    echo "launched $session on GPU $gpu"
done
