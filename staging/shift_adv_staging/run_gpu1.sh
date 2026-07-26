#!/usr/bin/env bash
set -euo pipefail

RUN_ROOT="${RUN_ROOT:-/mnt/data/dzh/DualLoRA/rebuttal_20260726_shift_adversarial_001}"
SOURCE_ROOT="/mnt/data/dzh/DualLoRA/rebuttal_20260726_shift_repr_001"
CODE="${RUN_ROOT}/code"
RESULTS="${RUN_ROOT}/results"
LOGS="${RUN_ROOT}/logs"
PYTHON="/home/ps/micromamba/envs/dzh/bin/python"
GPU_INDEX="${GPU_INDEX:-1}"
export CONDA_PREFIX="/home/ps/micromamba/envs/dzh"
export PATH="${CONDA_PREFIX}/bin:${PATH}"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
mkdir -p "${RESULTS}" "${LOGS}"

timestamp() {
  date -Is
}

wait_for_gpu() {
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

run_step() {
  local name="$1"
  local completion_file="$2"
  shift 2
  if [[ -f "${completion_file}" ]]; then
    echo "$(timestamp) skip_complete=${name}"
    return
  fi
  wait_for_gpu
  echo "$(timestamp) start=${name}"
  CUDA_VISIBLE_DEVICES="${GPU_INDEX}" "$@" >"${LOGS}/${name}.log" 2>&1
  echo "$(timestamp) finish=${name}"
}

run_step \
  natural \
  "${RESULTS}/natural/natural_shift_pgd_summary.json" \
  "${PYTHON}" -u "${CODE}/evaluate_shift_pgd.py" \
    --mode natural \
    --manifest "${CODE}/models_cifar10.json" \
    --cifar101-root "${SOURCE_ROOT}/data/CIFAR-10.1" \
    --cinic-test-root "/mnt/data/dzh/DualLoRA/cinic10_20260725_001/data/CINIC-10/test" \
    --output-dir "${RESULTS}/natural"

run_step \
  cifar10c \
  "${RESULTS}/cifar10c/cifar10c_pgd_summary.json" \
  "${PYTHON}" -u "${CODE}/evaluate_shift_pgd.py" \
    --mode corruption \
    --dataset cifar10c \
    --manifest "${CODE}/models_cifar10.json" \
    --corruption-root "${SOURCE_ROOT}/data/CIFAR-10-C" \
    --output-dir "${RESULTS}/cifar10c"

run_step \
  cifar100c \
  "${RESULTS}/cifar100c/cifar100c_pgd_summary.json" \
  "${PYTHON}" -u "${CODE}/evaluate_shift_pgd.py" \
    --mode corruption \
    --dataset cifar100c \
    --manifest "${CODE}/models_cifar100.json" \
    --corruption-root "${SOURCE_ROOT}/data/CIFAR-100-C" \
    --output-dir "${RESULTS}/cifar100c"

run_step \
  tinyimagenetc \
  "${RESULTS}/tinyimagenetc/tinyimagenetc_pgd_summary.json" \
  "${PYTHON}" -u "${CODE}/evaluate_shift_pgd.py" \
    --mode corruption \
    --dataset tinyimagenetc \
    --manifest "${CODE}/models_tinyimagenet.json" \
    --corruption-root "${SOURCE_ROOT}/data/Tiny-ImageNet-C" \
    --output-dir "${RESULTS}/tinyimagenetc"

"${PYTHON}" -u "${CODE}/summarize_shift_pgd.py" \
  --results-root "${RESULTS}" \
  --output "${RESULTS}/SHIFT_PGD_TABLE.md" \
  >"${LOGS}/summary.log" 2>&1
echo "$(timestamp) complete=shift_pgd"
