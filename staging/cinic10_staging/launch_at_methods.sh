#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/data/dzh/DualLoRA/cinic10_20260725_001
SOURCE=/mnt/data/dzh/DualLoRA/When-Adversarial-Training-Meets-Vision-Transformers-main
DATA="$ROOT/data/CINIC-10"
INIT="$ROOT/checkpoints/cinic_clean_selected.pth"
MASK="$ROOT/checkpoints/cinic_saft_mask_top5.pth"
PYTHON=/home/ps/micromamba/envs/dzh/bin/python
export CONDA_PREFIX=/home/ps/micromamba/envs/dzh

mkdir -p "$ROOT/run/full" "$ROOT/run/lora" "$ROOT/run/saft" "$ROOT/logs"

launch_method() {
  local method=$1
  local gpu=$2
  shift 2
  CUDA_VISIBLE_DEVICES="$gpu" nohup "$PYTHON" -u "$ROOT/code/train_cinic_at.py" \
    --method "$method" \
    --source-dir "$SOURCE" \
    --data-dir "$DATA" \
    --init-checkpoint "$INIT" \
    --run-dir "$ROOT/run/$method" \
    --epochs 40 --batch-size 128 --eval-batch-size 256 --workers 10 \
    --lr 0.04 --attack-steps 10 --seed 42 "$@" \
    > "$ROOT/logs/${method}_train.log" 2>&1 &
  local pid=$!
  printf '%s\n' "$pid" > "$ROOT/run/$method/pid"
  printf '%s pid=%s gpu=%s\n' "$method" "$pid" "$gpu"
}

launch_method full 0
launch_method lora 2 --lora-rank 32 --lora-alpha 1.0
launch_method saft 3 --mask "$MASK"
