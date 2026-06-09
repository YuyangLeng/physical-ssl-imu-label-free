#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/workspace/datasets/dip_imu}"
OUT_DIR="${OUT_DIR:-/workspace/datasets/dip_imu/converted_sparse6_belly_pelvis}"

python scripts/prepare_dip_imu_sparse6.py \
  --data_root "${DATA_ROOT}" \
  --out_dir "${OUT_DIR}"
