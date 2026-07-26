#!/usr/bin/env bash
set -euo pipefail

TASK_DOWNLOAD_ROOT="/tmp/neurips23359_corruption_downloads"
PART_DIR="${TASK_DOWNLOAD_ROOT}/Tiny-ImageNet-C.parts"
TARGET="${TASK_DOWNLOAD_ROOT}/Tiny-ImageNet-C.segmented.tar"
ASSEMBLING="${TARGET}.assembling"
SLOW_PARTIAL="${TASK_DOWNLOAD_ROOT}/Tiny-ImageNet-C.tar"
REMOTE_RUN="/mnt/data/dzh/DualLoRA/rebuttal_20260726_shift_repr_001"
REMOTE_ARCHIVE="${REMOTE_RUN}/data/downloads/Tiny-ImageNet-C.tar"
REMOTE_MARKER="${REMOTE_RUN}/data/Tiny-ImageNet-C/.complete"
URL="https://zenodo.org/api/records/8206060/files/Tiny-ImageNet-C.tar/content"
TOTAL_BYTES=1794775040
CHUNK_BYTES=16777216
PARALLEL=32
EXPECTED_MD5="f9c9a9dbdc11469f0b850190f7ad8be1"

timestamp() {
  date "+%Y-%m-%dT%H:%M:%S%z"
}

mkdir -p "${TASK_DOWNLOAD_ROOT}" "${PART_DIR}"
if [[ -f "${SLOW_PARTIAL}" ]]; then
  slow_size="$(stat -f %z "${SLOW_PARTIAL}")"
  if [[ "${slow_size}" -lt "${TOTAL_BYTES}" ]]; then
    mv "${SLOW_PARTIAL}" "${SLOW_PARTIAL}.slow-partial"
    echo "$(timestamp) preserved_slow_partial=${SLOW_PARTIAL}.slow-partial bytes=${slow_size}"
  fi
fi

download_part() {
  local index="$1"
  local start end expected part temporary actual
  start=$((index * CHUNK_BYTES))
  end=$((start + CHUNK_BYTES - 1))
  if (( end >= TOTAL_BYTES )); then
    end=$((TOTAL_BYTES - 1))
  fi
  expected=$((end - start + 1))
  part="$(printf "%s/part.%04d" "${PART_DIR}" "${index}")"
  temporary="${part}.tmp"
  if [[ -f "${part}" ]]; then
    actual="$(stat -f %z "${part}")"
    if [[ "${actual}" -eq "${expected}" ]]; then
      echo "$(timestamp) reuse_part=${index} bytes=${actual}"
      return
    fi
  fi
  curl --fail --location --silent --show-error --retry 20 --retry-delay 2 \
    --connect-timeout 30 --speed-limit 1024 --speed-time 30 \
    --max-filesize "${expected}" --range "${start}-${end}" \
    --output "${temporary}" "${URL}"
  actual="$(stat -f %z "${temporary}")"
  if [[ "${actual}" -ne "${expected}" ]]; then
    echo "$(timestamp) part_size_mismatch=${index} expected=${expected} actual=${actual}" >&2
    return 1
  fi
  mv "${temporary}" "${part}"
  echo "$(timestamp) part_complete=${index} bytes=${actual}"
}

part_count=$(((TOTAL_BYTES + CHUNK_BYTES - 1) / CHUNK_BYTES))
echo "$(timestamp) segmented_download_start parts=${part_count} parallel=${PARALLEL}"
batch_count=0
for index in $(seq 0 $((part_count - 1))); do
  download_part "${index}" &
  batch_count=$((batch_count + 1))
  if (( batch_count == PARALLEL )); then
    wait
    batch_count=0
  fi
done
wait

for index in $(seq 0 $((part_count - 1))); do
  start=$((index * CHUNK_BYTES))
  end=$((start + CHUNK_BYTES - 1))
  if (( end >= TOTAL_BYTES )); then
    end=$((TOTAL_BYTES - 1))
  fi
  expected=$((end - start + 1))
  part="$(printf "%s/part.%04d" "${PART_DIR}" "${index}")"
  actual="$(stat -f %z "${part}")"
  test "${actual}" -eq "${expected}"
done

: > "${ASSEMBLING}"
for index in $(seq 0 $((part_count - 1))); do
  part="$(printf "%s/part.%04d" "${PART_DIR}" "${index}")"
  cat "${part}" >> "${ASSEMBLING}"
done
assembled_size="$(stat -f %z "${ASSEMBLING}")"
test "${assembled_size}" -eq "${TOTAL_BYTES}"
actual_md5="$(md5 -q "${ASSEMBLING}")"
test "${actual_md5}" = "${EXPECTED_MD5}"
mv "${ASSEMBLING}" "${TARGET}"
echo "$(timestamp) assembled_md5_ok=${actual_md5} bytes=${assembled_size}"

ssh Jump4090 "mkdir -p '${REMOTE_RUN}/data/downloads'"
scp "${TARGET}" "Jump4090:${REMOTE_ARCHIVE}"
ssh Jump4090 \
  "DATA_ROOT='${REMOTE_RUN}/data' '${REMOTE_RUN}/code/prepare_datasets.sh' tinyimagenetc"
ssh Jump4090 "test -f '${REMOTE_MARKER}'"

rm -f -- "${TARGET}" "${SLOW_PARTIAL}.slow-partial"
rm -f -- "${PART_DIR}"/part.* "${PART_DIR}"/part.*.tmp
rmdir "${PART_DIR}"
echo "$(timestamp) remote_ready=Tiny-ImageNet-C local_temp_removed=true"
