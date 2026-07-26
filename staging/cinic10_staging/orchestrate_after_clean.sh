#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/data/dzh/DualLoRA/cinic10_20260725_001
SOURCE=/mnt/data/dzh/DualLoRA/When-Adversarial-Training-Meets-Vision-Transformers-main
DATA="$ROOT/data/CINIC-10"
PYTHON=/home/ps/micromamba/envs/dzh/bin/python
export CONDA_PREFIX=/home/ps/micromamba/envs/dzh

LOCK="$ROOT/run/orchestrator_pgd_only.lock"
mkdir "$LOCK"
trap 'status=$?; printf "failed status=%s line=%s time=%s\n" "$status" "$LINENO" "$(date -Iseconds)" > "$ROOT/PIPELINE_FAILED"; exit "$status"' ERR
printf 'waiting_for_clean %s\n' "$(date -Iseconds)" > "$ROOT/pipeline_status.txt"

wait_for_clean() {
  local name=$1
  local pid
  pid=$(tr -d '\n' < "$ROOT/run/$name/pid")
  while kill -0 "$pid" 2>/dev/null; do
    local command
    command=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)
    case "$command" in
      *"$ROOT/code/train_cinic_clean.py"*"$ROOT/run/$name"*) sleep 60 ;;
      *) break ;;
    esac
  done
  test -s "$ROOT/run/$name/summary.json"
  test -s "$ROOT/run/$name/best_clean.pth"
}

for candidate in clean_lr0p01 clean_lr0p02 clean_lr0p04; do
  wait_for_clean "$candidate"
done

printf 'selecting_clean %s\n' "$(date -Iseconds)" > "$ROOT/pipeline_status.txt"
"$PYTHON" "$ROOT/code/select_best_clean.py" \
  --root "$ROOT" \
  --candidate clean_lr0p01 \
  --candidate clean_lr0p02 \
  --candidate clean_lr0p04 \
  --output "$ROOT/checkpoints/cinic_clean_selected.pth" \
  > "$ROOT/logs/select_best_clean.log" 2>&1

launch_at() {
  local method=$1
  local gpu=$2
  shift 2
  mkdir -p "$ROOT/run/$method"
  CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" -u "$ROOT/code/train_cinic_at.py" \
    --method "$method" \
    --source-dir "$SOURCE" \
    --data-dir "$DATA" \
    --init-checkpoint "$ROOT/checkpoints/cinic_clean_selected.pth" \
    --run-dir "$ROOT/run/$method" \
    --epochs 40 --batch-size 128 --eval-batch-size 256 --workers 10 \
    --lr 0.04 --attack-steps 10 --seed 42 --checkpoint-every 20 "$@" \
    > "$ROOT/logs/${method}_train.log" 2>&1
}

printf 'full_lora_training_and_saft_selection %s\n' "$(date -Iseconds)" > "$ROOT/pipeline_status.txt"
mkdir -p "$ROOT/run/full" "$ROOT/run/lora" "$ROOT/run/saft"
launch_at full 0 &
pid_full=$!
printf '%s\n' "$pid_full" > "$ROOT/run/full/pid"
launch_at lora 2 --lora-rank 32 --lora-alpha 1.0 &
pid_lora=$!
printf '%s\n' "$pid_lora" > "$ROOT/run/lora/pid"

if ! CUDA_VISIBLE_DEVICES=3 "$PYTHON" -u "$ROOT/code/select_cinic_saft.py" \
  --source-dir "$SOURCE" \
  --data-dir "$DATA" \
  --checkpoint "$ROOT/checkpoints/cinic_clean_selected.pth" \
  --output-dir "$ROOT/checkpoints/saft_selection" \
  --batch-size 128 --workers 10 --attack-steps 10 --top-ratio 0.05 --seed 42 \
  > "$ROOT/logs/saft_selection.log" 2>&1; then
  kill "$pid_full" "$pid_lora" 2>/dev/null || true
  exit 1
fi
cp "$ROOT/checkpoints/saft_selection/cinic_saft_mask_top5.pth" \
  "$ROOT/checkpoints/cinic_saft_mask_top5.pth"

printf 'three_method_training %s\n' "$(date -Iseconds)" > "$ROOT/pipeline_status.txt"
launch_at saft 3 --mask "$ROOT/checkpoints/cinic_saft_mask_top5.pth" &
pid_saft=$!
printf '%s\n' "$pid_saft" > "$ROOT/run/saft/pid"

wait "$pid_full"
wait "$pid_lora"
wait "$pid_saft"

"$PYTHON" "$ROOT/code/aggregate_cinic.py" --root "$ROOT" --skip-autoattack \
  > "$ROOT/logs/aggregate.log" 2>&1
printf 'complete_pgd_only %s\n' "$(date -Iseconds)" > "$ROOT/pipeline_status.txt"
touch "$ROOT/COMPLETE_PGD_ONLY"
