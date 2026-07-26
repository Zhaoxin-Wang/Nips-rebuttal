#!/usr/bin/env bash
set -euo pipefail

RUN_ROOT="${RUN_ROOT:-/mnt/data/dzh/DualLoRA/rebuttal_20260726_shift_repr_001}"
RESULTS="${RUN_ROOT}/results/E1"
PYTHON="${PYTHON:-/home/ps/micromamba/envs/dzh/bin/python}"
export CONDA_PREFIX="/home/ps/micromamba/envs/dzh"
export PATH="${CONDA_PREFIX}/bin:${PATH}"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

required=(
  "${RESULTS}/cifar10c/cifar10c_summary.json"
  "${RESULTS}/cifar100c/cifar100c_summary.json"
  "${RESULTS}/tinyimagenetc/tinyimagenetc_summary.json"
)

while true; do
  missing=0
  for path in "${required[@]}"; do
    if [[ ! -f "${path}" ]]; then
      missing=$((missing + 1))
    fi
  done
  if [[ "${missing}" -eq 0 ]]; then
    break
  fi
  echo "$(date -Is) waiting_for_e1_summaries missing=${missing}"
  sleep 60
done

"${PYTHON}" -u "${RUN_ROOT}/code/summarize_e1.py" \
  --results-root "${RESULTS}" \
  --output-dir "${RESULTS}/combined"
