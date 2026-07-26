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
CINIC_TEST="/mnt/data/dzh/DualLoRA/cinic10_20260725_001/data/CINIC-10/test"
PYTHON="${PYTHON:-/home/ps/micromamba/envs/dzh/bin/python}"
GPU_INDEX="${GPU_INDEX:-1}"
export CONDA_PREFIX="/home/ps/micromamba/envs/dzh"
export PATH="${CONDA_PREFIX}/bin:${PATH}"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
mkdir -p "${RESULTS}" "${LOGS}"

timestamp() {
  date -Is
}

wait_for_gpu() {
  echo "$(timestamp) waiting_for_gpu=${GPU_INDEX}"
  while true; do
    local pids
    pids="$(nvidia-smi -i "${GPU_INDEX}" --query-compute-apps=pid \
      --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' || true)"
    if [[ -z "${pids}" ]]; then
      local used
      used="$(nvidia-smi -i "${GPU_INDEX}" --query-gpu=memory.used \
        --format=csv,noheader,nounits)"
      if [[ "${used}" -lt 1000 ]]; then
        echo "$(timestamp) gpu_ready=${GPU_INDEX} memory_used_mib=${used}"
        return
      fi
    fi
    echo "$(timestamp) gpu_busy=${GPU_INDEX} pids=${pids:-none}"
    sleep 60
  done
}

run_step() {
  local name="$1"
  local completion_file="$2"
  shift 2
  if [[ -f "${completion_file}" ]]; then
    echo "$(timestamp) skip_complete=${name} file=${completion_file}"
    return
  fi
  echo "$(timestamp) start=${name}"
  CUDA_VISIBLE_DEVICES="${GPU_INDEX}" "$@" \
    >"${LOGS}/${name}.log" 2>&1
  echo "$(timestamp) finish=${name}"
}

wait_for_gpu

run_step \
  "E2_natural_shift" \
  "${RESULTS}/E2/natural_shift_summary.json" \
  "${PYTHON}" -u "${CODE}/evaluate_natural_shift.py" \
    --manifest "${CODE}/models_cifar10.json" \
    --cifar-root "${CIFAR10_ROOT}" \
    --cifar101-root "${DATA}/CIFAR-10.1" \
    --cinic-test-root "${CINIC_TEST}" \
    --output-dir "${RESULTS}/E2"

run_step \
  "E4_CKA" \
  "${RESULTS}/E4/cka_summary.json" \
  "${PYTHON}" -u "${CODE}/extract_cka.py" \
    --manifest "${CODE}/models_cifar10.json" \
    --cifar-root "${CIFAR10_ROOT}" \
    --output-dir "${RESULTS}/E4"

run_step \
  "E5_linear_probe" \
  "${RESULTS}/E5/linear_probe_summary.json" \
  "${PYTHON}" -u "${CODE}/linear_probe.py" \
    --manifest "${CODE}/models_cifar10.json" \
    --model-names pretrained full lora saft \
    --cifar100-root "${CIFAR100_ROOT}" \
    --output-dir "${RESULTS}/E5"

if [[ -f "${CODE}/models_s1_s2.json" ]]; then
  run_step \
    "E8_linear_probe" \
    "${RESULTS}/E8/linear_probe_summary.json" \
    "${PYTHON}" -u "${CODE}/linear_probe.py" \
      --manifest "${CODE}/models_s1_s2.json" \
      --model-names s1 s2 \
      --cifar100-root "${CIFAR100_ROOT}" \
      --output-dir "${RESULTS}/E8"
else
  echo "$(timestamp) E8_blocked=models_s1_s2.json_missing" \
    >"${RESULTS}/E8_BLOCKED.txt"
fi

if [[ -f "${DATA}/CIFAR-10-C/.complete" ]]; then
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
  echo "$(timestamp) E1_cifar10c_blocked=data_not_ready" \
    >"${RESULTS}/E1_CIFAR10C_BLOCKED.txt"
fi

if [[ -f "${CODE}/models_cifar100.json" && -f "${DATA}/CIFAR-100-C/.complete" ]]; then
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
  echo "$(timestamp) E1_cifar100c_blocked=manifest_or_data_not_ready" \
    >"${RESULTS}/E1_CIFAR100C_BLOCKED.txt"
fi

if [[ -f "${CODE}/models_tinyimagenet.json" && -f "${DATA}/Tiny-ImageNet-C/.complete" ]]; then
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
  echo "$(timestamp) E1_tinyimagenetc_blocked=manifest_or_data_not_ready" \
    >"${RESULTS}/E1_TINYIMAGENETC_BLOCKED.txt"
fi

echo "$(timestamp) orchestrator_complete"
