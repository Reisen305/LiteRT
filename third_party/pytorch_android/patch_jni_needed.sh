#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 <libgsv_vits_jni.so>" >&2
  exit 2
fi

so="$1"
if ! command -v patchelf >/dev/null 2>&1; then
  echo "patchelf is required to add DT_NEEDED=libpytorch_jni.so" >&2
  exit 3
fi

chmod u+w "$so"
patchelf --add-needed libpytorch_jni.so "$so"
printf 'patched %s\n' "$so"
