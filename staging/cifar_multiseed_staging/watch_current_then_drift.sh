#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/amax/workspace/wzx/DualLoRA/rebuttal_20260726_rcp_seed_001
SOURCE=/home/amax/workspace/wzx/DualLoRA/When-Adversarial-Training-Meets-Vision-Transformers-main
INIT=/home/amax/workspace/wzx/DualLoRA/checkpoints/clean_96_acc_vit.pth
MASK="$ROOT/checkpoints/important_robust_neurons_5percent_pgd.pth"
CALIBRATION="$ROOT/data/pgd20_cifar10_adversaries_epsilon8"
PYTHON=/home/amax/workspace/wzx/envs/dora-cu128/bin/python

trap 'status=$?; printf "failed status=%s line=%s time=%s\n" "$status" "$LINENO" "$(date -Iseconds)" > "$ROOT/DRIFT_PIPELINE_FAILED"; exit "$status"' ERR
printf 'waiting_for_full_and_saft_seed42 %s\n' "$(date -Iseconds)" > "$ROOT/drift_pipeline_status.txt"

wait_for_trainer() {
  local method=$1
  local pid_file="$ROOT/current_${method}_trainer.pid"
  local pid
  pid=$(tr -d '\n' < "$pid_file")
  while kill -0 "$pid" 2>/dev/null; do
    local command
    command=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)
    case "$command" in
      *train_cifar_multiseed.py*"--method $method"*"$ROOT/runs/${method}_seed42"*)
        sleep 60
        ;;
      *)
        break
        ;;
    esac
  done
  test -s "$ROOT/runs/${method}_seed42/final_metrics.json"
  for epoch in 010 020 030 040; do
    test -s "$ROOT/runs/${method}_seed42/checkpoint_epoch_${epoch}.pth"
  done
}

wait_for_trainer full
wait_for_trainer saft

run_drift() {
  local trajectory=$1
  local gpu=$2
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

printf 'computing_full_and_saft_drift %s\n' "$(date -Iseconds)" > "$ROOT/drift_pipeline_status.txt"
run_drift full 0 &
pid_full=$!
run_drift saft 1 &
pid_saft=$!
wait "$pid_full"
wait "$pid_saft"

printf 'complete %s\n' "$(date -Iseconds)" > "$ROOT/drift_pipeline_status.txt"
touch "$ROOT/DRIFT_COMPLETE"
