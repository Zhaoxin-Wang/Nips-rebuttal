#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/amax/workspace/wzx/DualLoRA/cinic10_20260725_001
SOURCE=/home/amax/workspace/wzx/DualLoRA/When-Adversarial-Training-Meets-Vision-Transformers-main
DATA="$ROOT/data/CINIC-10"
INIT=/home/amax/workspace/wzx/DualLoRA/checkpoints/clean_96_acc_vit.pth
PYTHON=/home/amax/workspace/wzx/envs/dora-cu128/bin/python

mkdir -p "$ROOT/run/clean_lr0p01" "$ROOT/run/clean_lr0p04" "$ROOT/logs"

CUDA_VISIBLE_DEVICES=0 nohup "$PYTHON" -u "$ROOT/code/train_cinic_clean.py" \
  --source-dir "$SOURCE" \
  --data-dir "$DATA" \
  --init-checkpoint "$INIT" \
  --run-dir "$ROOT/run/clean_lr0p01" \
  --epochs 40 --batch-size 256 --workers 12 --lr 0.01 --seed 42 \
  > "$ROOT/logs/clean_lr0p01.log" 2>&1 &
pid0=$!

CUDA_VISIBLE_DEVICES=1 nohup "$PYTHON" -u "$ROOT/code/train_cinic_clean.py" \
  --source-dir "$SOURCE" \
  --data-dir "$DATA" \
  --init-checkpoint "$INIT" \
  --run-dir "$ROOT/run/clean_lr0p04" \
  --epochs 40 --batch-size 256 --workers 12 --lr 0.04 --seed 42 \
  > "$ROOT/logs/clean_lr0p04.log" 2>&1 &
pid1=$!

printf '%s\n' "$pid0" > "$ROOT/run/clean_lr0p01/pid"
printf '%s\n' "$pid1" > "$ROOT/run/clean_lr0p04/pid"
printf 'clean_lr0p01 pid=%s gpu=0\nclean_lr0p04 pid=%s gpu=1\n' "$pid0" "$pid1"

