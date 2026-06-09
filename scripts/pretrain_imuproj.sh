#!/usr/bin/env bash
set -euo pipefail

python scripts/pretrain_imuproj.py \
  --dataset_dir "${DATASET_DIR:-/workspace/datasets/dip_imu/converted_sparse6_belly_pelvis}" \
  --out_dir "${OUT_DIR:-outputs/pretrain/imuproj_dip_sparse6_1024w}" \
  --epochs "${EPOCHS:-10}"
