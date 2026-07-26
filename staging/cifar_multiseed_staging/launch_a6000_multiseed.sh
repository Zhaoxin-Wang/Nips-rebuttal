#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/amax/workspace/wzx/DualLoRA/rebuttal_20260726_rcp_seed_001
SOURCE=/home/amax/workspace/wzx/DualLoRA/When-Adversarial-Training-Meets-Vision-Transformers-main
DATA=/home/amax/workspace/wzx/DualLoRA/dataset
INIT=/home/amax/workspace/wzx/DualLoRA/checkpoints/clean_96_acc_vit.pth
MASK="$ROOT/checkpoints/important_robust_neurons_5percent_pgd.pth"
CALIBRATION="$ROOT/data/pgd20_cifar10_adversaries_epsilon8"
PYTHON=/home/amax/workspace/wzx/envs/dora-cu128/bin/python

mkdir -p "$ROOT/runs" "$ROOT/logs" "$ROOT/results" "$ROOT/checkpoints"
trap 'status=$?; printf "failed status=%s line=%s time=%s\n" "$status" "$LINENO" "$(date -Iseconds)" > "$ROOT/PIPELINE_FAILED"; exit "$status"' ERR

run_training() {
  local method=$1
  local seed=$2
  local gpu=$3
  local run_dir="$ROOT/runs/${method}_seed${seed}"
  mkdir -p "$run_dir"
  local extra=()
  if [[ "$method" == saft ]]; then
    extra=(--mask "$MASK")
  elif [[ "$method" == lora ]]; then
    extra=(--lora-rank 32 --lora-alpha 1.0)
  fi
  printf 'running method=%s seed=%s gpu=%s time=%s\n' \
    "$method" "$seed" "$gpu" "$(date -Iseconds)" > "$ROOT/status_gpu${gpu}.txt"
  CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" -u "$ROOT/code/train_cifar_multiseed.py" \
    --method "$method" \
    --source-dir "$SOURCE" \
    --data-dir "$DATA" \
    --init-checkpoint "$INIT" \
    --run-dir "$run_dir" \
    --epochs 40 --batch-size 128 --eval-batch-size 256 --workers 12 \
    --lr 0.04 --attack-steps 10 --seed "$seed" "${extra[@]}" \
    > "$ROOT/logs/${method}_seed${seed}.log" 2>&1
}

run_drift() {
  local trajectory=$1
  local gpu=$2
  printf 'running rcp_drift=%s gpu=%s time=%s\n' \
    "$trajectory" "$gpu" "$(date -Iseconds)" > "$ROOT/status_gpu${gpu}.txt"
  CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" -u "$ROOT/code/measure_rcp_drift.py" \
    --trajectory "$trajectory" \
    --source-dir "$SOURCE" \
    --calibration-data "$CALIBRATION" \
    --init-checkpoint "$INIT" \
    --reference-mask "$MASK" \
    --run-dir "$ROOT/runs/${trajectory}_seed42" \
    --output-dir "$ROOT/results/rcp_drift_${trajectory}" \
    --batch-size 128 --workers 12 --top-ratio 0.05 --calibration-seed 42 \
    > "$ROOT/logs/rcp_drift_${trajectory}.log" 2>&1
}

queue_gpu0() {
  run_training full 42 0
  run_drift full 0
  run_training lora 42 0
  run_training full 113 0
  run_training saft 113 0
  run_training lora 456 0
  printf 'queue_complete gpu=0 time=%s\n' "$(date -Iseconds)" > "$ROOT/status_gpu0.txt"
}

queue_gpu1() {
  run_training saft 42 1
  run_drift saft 1
  run_training lora 113 1
  run_training saft 456 1
  run_training full 456 1
  printf 'queue_complete gpu=1 time=%s\n' "$(date -Iseconds)" > "$ROOT/status_gpu1.txt"
}

queue_gpu0 &
pid0=$!
queue_gpu1 &
pid1=$!
printf '%s\n' "$pid0" > "$ROOT/queue_gpu0.pid"
printf '%s\n' "$pid1" > "$ROOT/queue_gpu1.pid"
wait "$pid0"
wait "$pid1"

"$PYTHON" "$ROOT/code/aggregate_multiseed.py" \
  --root "$ROOT" --seeds 42 113 456 \
  > "$ROOT/logs/aggregate_multiseed.log" 2>&1
printf 'complete %s\n' "$(date -Iseconds)" > "$ROOT/pipeline_status.txt"
touch "$ROOT/COMPLETE"
