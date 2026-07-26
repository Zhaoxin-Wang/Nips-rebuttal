#!/usr/bin/env bash
set -euo pipefail

RUN_ROOT="${RUN_ROOT:-/mnt/data/dzh/DualLoRA/rebuttal_20260726_shift_repr_001}"
CODE="${RUN_ROOT}/code"
DATA="${RUN_ROOT}/data"
RESULTS="${RUN_ROOT}/results"
LOGS="${RUN_ROOT}/logs"
SOURCE="/mnt/data/dzh/DualLoRA/When-Adversarial-Training-Meets-Vision-Transformers-main"
CIFAR10_ROOT="${SOURCE}/dataset"
CIFAR100_ROOT="/mnt/data/dzh/DualLoRA/dataset"
TINY_ROOT="/mnt/data/dzh/DualLoRA/dataset/tiny-imagenet-200/val"
PYTHON="${PYTHON:-/home/ps/micromamba/envs/dzh/bin/python}"
GPU_INDEX="${GPU_INDEX:-1}"
PRIMARY_PID="${PRIMARY_PID:?PRIMARY_PID must identify the running primary orchestrator}"
export CONDA_PREFIX="/home/ps/micromamba/envs/dzh"
export PATH="${CONDA_PREFIX}/bin:${PATH}"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
mkdir -p "${RESULTS}" "${LOGS}"

timestamp() {
  date -Is
}

wait_for_process() {
  local pid="$1"
  while kill -0 "${pid}" 2>/dev/null; do
    echo "$(timestamp) waiting_for_primary_pid=${pid}"
    sleep 60
  done
  echo "$(timestamp) primary_finished_pid=${pid}"
}

wait_for_gpu() {
  echo "$(timestamp) waiting_for_gpu=${GPU_INDEX}"
  while true; do
    local pids used
    pids="$(nvidia-smi -i "${GPU_INDEX}" --query-compute-apps=pid \
      --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' || true)"
    used="$(nvidia-smi -i "${GPU_INDEX}" --query-gpu=memory.used \
      --format=csv,noheader,nounits)"
    if [[ -z "${pids}" && "${used}" -lt 1000 ]]; then
      echo "$(timestamp) gpu_ready=${GPU_INDEX} memory_used_mib=${used}"
      return
    fi
    echo "$(timestamp) gpu_busy=${GPU_INDEX} pids=${pids:-none} memory_used_mib=${used}"
    sleep 60
  done
}

wait_for_file() {
  local path="$1"
  local label="$2"
  local timeout_seconds="${3:-57600}"
  local started now
  started="$(date +%s)"
  while [[ ! -f "${path}" ]]; do
    now="$(date +%s)"
    if (( now - started >= timeout_seconds )); then
      echo "$(timestamp) timeout=${label} path=${path}"
      return 1
    fi
    echo "$(timestamp) waiting_for=${label} path=${path}"
    sleep 60
  done
  echo "$(timestamp) ready=${label} path=${path}"
}

run_step() {
  local name="$1"
  local completion_file="$2"
  shift 2
  if [[ -f "${completion_file}" ]]; then
    echo "$(timestamp) skip_complete=${name} file=${completion_file}"
    return
  fi
  wait_for_gpu
  echo "$(timestamp) start=${name}"
  CUDA_VISIBLE_DEVICES="${GPU_INDEX}" "$@" >"${LOGS}/${name}.log" 2>&1
  echo "$(timestamp) finish=${name}"
}

wait_for_process "${PRIMARY_PID}"

run_step \
  "validate_cifar100_checkpoints" \
  "${RESULTS}/validation/cifar100_clean.json" \
  "${PYTHON}" -u "${CODE}/validate_manifest_clean.py" \
    --manifest "${CODE}/models_cifar100.json" \
    --dataset cifar100 \
    --data-root "${CIFAR100_ROOT}" \
    --output "${RESULTS}/validation/cifar100_clean.json"

run_step \
  "validate_tinyimagenet_checkpoints" \
  "${RESULTS}/validation/tinyimagenet_clean.json" \
  "${PYTHON}" -u "${CODE}/validate_manifest_clean.py" \
    --manifest "${CODE}/models_tinyimagenet.json" \
    --dataset tinyimagenet \
    --data-root "${TINY_ROOT}" \
    --output "${RESULTS}/validation/tinyimagenet_clean.json"

if wait_for_file "${DATA}/CIFAR-10-C/.complete" "CIFAR-10-C"; then
  run_step \
    "E1_cifar10c" \
    "${RESULTS}/E1/cifar10c/cifar10c_summary.json" \
    "${PYTHON}" -u "${CODE}/evaluate_corruptions.py" \
      --dataset cifar10c \
      --manifest "${CODE}/models_cifar10.json" \
      --corruption-root "${DATA}/CIFAR-10-C" \
      --clean-root "${CIFAR10_ROOT}" \
      --output-dir "${RESULTS}/E1/cifar10c"
else
  echo "$(timestamp) blocked=E1_cifar10c reason=data_timeout"
fi

if wait_for_file "${DATA}/CIFAR-100-C/.complete" "CIFAR-100-C"; then
  run_step \
    "E1_cifar100c" \
    "${RESULTS}/E1/cifar100c/cifar100c_summary.json" \
    "${PYTHON}" -u "${CODE}/evaluate_corruptions.py" \
      --dataset cifar100c \
      --manifest "${CODE}/models_cifar100.json" \
      --corruption-root "${DATA}/CIFAR-100-C" \
      --clean-root "${CIFAR100_ROOT}" \
      --output-dir "${RESULTS}/E1/cifar100c"
else
  echo "$(timestamp) blocked=E1_cifar100c reason=data_timeout"
fi

if wait_for_file "${DATA}/Tiny-ImageNet-C/.complete" "Tiny-ImageNet-C"; then
  run_step \
    "E1_tinyimagenetc" \
    "${RESULTS}/E1/tinyimagenetc/tinyimagenetc_summary.json" \
    "${PYTHON}" -u "${CODE}/evaluate_corruptions.py" \
      --dataset tinyimagenetc \
      --manifest "${CODE}/models_tinyimagenet.json" \
      --corruption-root "${DATA}/Tiny-ImageNet-C" \
      --clean-root "${TINY_ROOT}" \
      --output-dir "${RESULTS}/E1/tinyimagenetc"
else
  echo "$(timestamp) blocked=E1_tinyimagenetc reason=data_timeout"
fi

echo "$(timestamp) post_primary_orchestrator_complete"
