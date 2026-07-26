#!/usr/bin/env bash
set -euo pipefail

target="/tmp/tiny_range_test.gV4iGy"
if [[ -d "${target}" ]]; then
  /bin/rm -rf -- "${target}"
  echo "removed=${target}"
else
  echo "already_absent=${target}"
fi
