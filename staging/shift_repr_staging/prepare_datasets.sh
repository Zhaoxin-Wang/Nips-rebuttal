#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-all}"
DATA_ROOT="${DATA_ROOT:-/mnt/data/dzh/DualLoRA/rebuttal_20260726_shift_repr_001/data}"
DOWNLOAD_ROOT="${DATA_ROOT}/downloads"
mkdir -p "${DATA_ROOT}" "${DOWNLOAD_ROOT}"

download_file() {
  local url="$1"
  local output="$2"
  if [[ -s "${output}" ]]; then
    echo "using_existing_download=${output}"
    return
  fi
  curl --fail --location --continue-at - --retry 20 --retry-delay 15 \
    --connect-timeout 30 --output "${output}" "${url}"
}

verify_sha256() {
  local expected="$1"
  local path="$2"
  echo "${expected}  ${path}" | sha256sum --check -
}

verify_md5() {
  local expected="$1"
  local path="$2"
  echo "${expected}  ${path}" | md5sum --check -
}

prepare_cifar101() {
  local target="${DATA_ROOT}/CIFAR-10.1"
  mkdir -p "${target}"
  download_file \
    "https://raw.githubusercontent.com/modestyachts/CIFAR-10.1/master/datasets/cifar10.1_v6_data.npy" \
    "${target}/cifar10.1_v6_data.npy"
  download_file \
    "https://raw.githubusercontent.com/modestyachts/CIFAR-10.1/master/datasets/cifar10.1_v6_labels.npy" \
    "${target}/cifar10.1_v6_labels.npy"
  verify_sha256 \
    "2997188e5816f5bd545dc77771b6227828c28146049fcecf3fa10775474cacc6" \
    "${target}/cifar10.1_v6_data.npy"
  verify_sha256 \
    "ae40beda001693674edc94d925ee8268cfe68905f8f9aff800c8dcdfcd6c9448" \
    "${target}/cifar10.1_v6_labels.npy"
  python - "${target}" <<'PY'
import sys
from pathlib import Path
import numpy as np
root = Path(sys.argv[1])
images = np.load(root / "cifar10.1_v6_data.npy", mmap_mode="r")
labels = np.load(root / "cifar10.1_v6_labels.npy", mmap_mode="r")
assert images.shape == (2000, 32, 32, 3), images.shape
assert images.dtype == np.uint8, images.dtype
assert labels.shape == (2000,), labels.shape
assert set(np.unique(labels).tolist()) == set(range(10))
print("CIFAR-10.1 v6 verified")
PY
  touch "${target}/.complete"
}

extract_archive_once() {
  local archive="$1"
  local expected_target="$2"
  local marker="${expected_target}/.complete"
  if [[ -f "${marker}" ]]; then
    echo "already_complete=${expected_target}"
    return
  fi
  if [[ -e "${expected_target}" ]]; then
    echo "Refusing to overwrite incomplete existing target: ${expected_target}" >&2
    return 1
  fi
  local staging
  staging="$(mktemp -d "${DATA_ROOT}/extract.XXXXXX")"
  tar -xf "${archive}" -C "${staging}"
  local entries
  entries="$(find "${staging}" -mindepth 1 -maxdepth 1 | wc -l)"
  if [[ "${entries}" -ne 1 ]]; then
    echo "Unexpected archive layout in ${archive}: ${entries} top-level entries" >&2
    return 1
  fi
  local extracted
  extracted="$(find "${staging}" -mindepth 1 -maxdepth 1 -print -quit)"
  mv "${extracted}" "${expected_target}"
  rmdir "${staging}"
  touch "${marker}"
}

prepare_cifar10c() {
  local archive="${DOWNLOAD_ROOT}/CIFAR-10-C.tar"
  download_file \
    "https://zenodo.org/api/records/2535967/files/CIFAR-10-C.tar/content" \
    "${archive}"
  verify_md5 "56bf5dcef84df0e2308c6dcbcbbd8499" "${archive}"
  extract_archive_once "${archive}" "${DATA_ROOT}/CIFAR-10-C"
}

prepare_cifar100c() {
  local archive="${DOWNLOAD_ROOT}/CIFAR-100-C.tar"
  download_file \
    "https://zenodo.org/api/records/3555552/files/CIFAR-100-C.tar/content" \
    "${archive}"
  verify_md5 "11f0ed0f1191edbf9fa23466ae6021d3" "${archive}"
  extract_archive_once "${archive}" "${DATA_ROOT}/CIFAR-100-C"
}

prepare_tinyimagenetc() {
  local archive="${DOWNLOAD_ROOT}/Tiny-ImageNet-C.tar"
  download_file \
    "https://zenodo.org/api/records/2536630/files/Tiny-ImageNet-C.tar/content" \
    "${archive}"
  verify_md5 "f9c9a9dbdc11469f0b850190f7ad8be1" "${archive}"
  extract_archive_once "${archive}" "${DATA_ROOT}/Tiny-ImageNet-C"
}

case "${MODE}" in
  small)
    prepare_cifar101
    ;;
  corruptions)
    prepare_cifar10c &
    pid_c10=$!
    prepare_cifar100c &
    pid_c100=$!
    prepare_tinyimagenetc &
    pid_tiny=$!
    wait "${pid_c10}"
    wait "${pid_c100}"
    wait "${pid_tiny}"
    ;;
  cifar10c)
    prepare_cifar10c
    ;;
  cifar100c)
    prepare_cifar100c
    ;;
  tinyimagenetc)
    prepare_tinyimagenetc
    ;;
  all)
    prepare_cifar101
    "${BASH_SOURCE[0]}" corruptions
    ;;
  *)
    echo "Usage: $0 [small|corruptions|cifar10c|cifar100c|tinyimagenetc|all]" >&2
    exit 2
    ;;
esac
