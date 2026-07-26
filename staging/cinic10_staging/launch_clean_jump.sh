#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/data/dzh/DualLoRA/cinic10_20260725_001
SOURCE=/mnt/data/dzh/DualLoRA/When-Adversarial-Training-Meets-Vision-Transformers-main
DATA="$ROOT/data/CINIC-10"
INIT=/mnt/data/dzh/DualLoRA/checkpoints/clean_96_acc_vit.pth
PYTHON=/home/ps/micromamba/envs/dzh/bin/python
export CONDA_PREFIX=/home/ps/micromamba/envs/dzh

launch_candidate() {
  local name=$1
  local gpu=$2
  local lr=$3
  mkdir -p "$ROOT/run/$name"
  CUDA_VISIBLE_DEVICES="$gpu" nohup "$PYTHON" -u "$ROOT/code/train_cinic_clean.py" \
    --source-dir "$SOURCE" \
    --data-dir "$DATA" \
    --init-checkpoint "$INIT" \
    --run-dir "$ROOT/run/$name" \
    --epochs 40 --batch-size 256 --workers 10 --lr "$lr" --seed 42 \
    > "$ROOT/logs/${name}.log" 2>&1 &
  local pid=$!
  printf '%s\n' "$pid" > "$ROOT/run/$name/pid"
  printf '%s pid=%s gpu=%s lr=%s\n' "$name" "$pid" "$gpu" "$lr"
}

mkdir -p "$ROOT/logs"
launch_candidate clean_lr0p01 0 0.01
launch_candidate clean_lr0p02 2 0.02
launch_candidate clean_lr0p04 3 0.04
