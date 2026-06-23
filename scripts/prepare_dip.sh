#!/usr/bin/env bash
set -euo pipefail

RAW_DIR="${RAW_DIR:-${DATA_ROOT:-/workspace/datasets/dip_imu/DIP_IMU}}"
OUT_DIR="${OUT_DIR:-/workspace/datasets/dip_imu/converted_sparse6_belly_pelvis}"

python scripts/prepare_dip_imu_sparse6.py \
  --raw_dir "${RAW_DIR}" \
  --out_dir "${OUT_DIR}" \
  --trim_nan
