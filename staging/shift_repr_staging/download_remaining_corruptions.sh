#!/usr/bin/env bash
set -euo pipefail

TASK_DOWNLOAD_ROOT="/tmp/neurips23359_corruption_downloads"
REMOTE_RUN="/mnt/data/dzh/DualLoRA/rebuttal_20260726_shift_repr_001"
REMOTE_DOWNLOADS="${REMOTE_RUN}/data/downloads"
REMOTE_PREPARE="${REMOTE_RUN}/code/prepare_datasets.sh"
mkdir -p "${TASK_DOWNLOAD_ROOT}"

timestamp() {
  date "+%Y-%m-%dT%H:%M:%S%z"
}

download_verify_upload_prepare() {
  local label="$1"
  local mode="$2"
  local url="$3"
  local filename="$4"
  local expected_md5="$5"
  local remote_marker="$6"
  local local_path="${TASK_DOWNLOAD_ROOT}/${filename}"

  echo "$(timestamp) start_download=${label}"
  curl --fail --location --continue-at - --retry 20 --retry-delay 15 \
    --connect-timeout 30 --output "${local_path}" "${url}"
  local actual_md5
  actual_md5="$(md5 -q "${local_path}")"
  if [[ "${actual_md5}" != "${expected_md5}" ]]; then
    echo "$(timestamp) md5_mismatch=${label} expected=${expected_md5} actual=${actual_md5}" >&2
    return 1
  fi
  echo "$(timestamp) md5_ok=${label} md5=${actual_md5}"
  ssh Jump4090 "mkdir -p '${REMOTE_DOWNLOADS}'"
  scp "${local_path}" "Jump4090:${REMOTE_DOWNLOADS}/${filename}"
  ssh Jump4090 \
    "DATA_ROOT='${REMOTE_RUN}/data' '${REMOTE_PREPARE}' '${mode}'"
  if ! ssh Jump4090 "test -f '${remote_marker}'"; then
    echo "$(timestamp) missing_remote_marker=${label} path=${remote_marker}" >&2
    return 1
  fi
  rm -f -- "${local_path}"
  echo "$(timestamp) remote_ready=${label} local_temp_removed=${local_path}"
}

download_verify_upload_prepare \
  "CIFAR-100-C" \
  "cifar100c" \
  "https://zenodo.org/api/records/3555552/files/CIFAR-100-C.tar/content" \
  "CIFAR-100-C.tar" \
  "11f0ed0f1191edbf9fa23466ae6021d3" \
  "${REMOTE_RUN}/data/CIFAR-100-C/.complete"

# The CIFAR-10-C transfer is handled by the first downloader. Reclaim its local
# temporary archive only after the remote extraction marker exists.
while ! ssh Jump4090 "test -f '${REMOTE_RUN}/data/CIFAR-10-C/.complete'"; do
  echo "$(timestamp) waiting_for_remote=CIFAR-10-C"
  sleep 60
done
rm -f -- "${TASK_DOWNLOAD_ROOT}/CIFAR-10-C.tar"
echo "$(timestamp) local_temp_removed=${TASK_DOWNLOAD_ROOT}/CIFAR-10-C.tar"

download_verify_upload_prepare \
  "Tiny-ImageNet-C" \
  "tinyimagenetc" \
  "https://zenodo.org/api/records/2536630/files/Tiny-ImageNet-C.tar/content" \
  "Tiny-ImageNet-C.tar" \
  "f9c9a9dbdc11469f0b850190f7ad8be1" \
  "${REMOTE_RUN}/data/Tiny-ImageNet-C/.complete"

echo "$(timestamp) corruption_downloads_complete"
