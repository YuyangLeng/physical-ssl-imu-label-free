#!/usr/bin/env bash
set -euo pipefail

python scripts/pretrain_imuproj.py \
  --dataset_dir "${DATASET_DIR:-/workspace/datasets/dip_imu/converted_sparse6_belly_pelvis}" \
  --out_dir "${OUT_DIR:-outputs/pretrain/imuproj_dip_sparse6_1024w}" \
  --epochs "${EPOCHS:-12}" \
  --temporal_mask_ratio "${TEMPORAL_MASK_RATIO:-0.15}" \
  --sensor_mask_ratio "${SENSOR_MASK_RATIO:-0.10}" \
  --val_temporal_mask_ratio "${VAL_TEMPORAL_MASK_RATIO:-0.15}" \
  --val_sensor_mask_ratio "${VAL_SENSOR_MASK_RATIO:-0.10}" \
  --full_recon_weight "${FULL_RECON_WEIGHT:-1.0}" \
  --input_noise_std "${INPUT_NOISE_STD:-0.01}" \
  --feature_dropout_prob "${FEATURE_DROPOUT_PROB:-0.01}" \
  --sensor_dropout_prob "${SENSOR_DROPOUT_PROB:-0.02}"
