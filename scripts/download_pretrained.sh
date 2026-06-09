#!/usr/bin/env bash
set -euo pipefail

URL="${PRETRAINED_WEIGHTS_URL:-${1:-}}"
OUT_DIR="${PRETRAINED_WEIGHTS_DIR:-pretrained}"

if [ -z "${URL}" ]; then
  echo "Set PRETRAINED_WEIGHTS_URL or pass the checkpoint URL as the first argument." >&2
  exit 2
fi

mkdir -p "${OUT_DIR}"
filename="$(basename "${URL%%\?*}")"
if [ -z "${filename}" ] || [ "${filename}" = "/" ]; then
  filename="physical_ssl_imu_pretrained.pt"
fi

curl -L "${URL}" -o "${OUT_DIR}/${filename}"
echo "${OUT_DIR}/${filename}"
