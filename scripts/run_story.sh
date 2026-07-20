#!/usr/bin/env bash
set -euo pipefail

DATASET_DIR="${DATASET_DIR:-/workspace/datasets/dip_imu/converted_sparse6_belly_pelvis}"
IMU_PROJ_DIR="${IMU_PROJ_DIR:-outputs/pretrain/imuproj_dip_sparse6_1024w}"
IMU_PROJ_CKPT="${IMU_PROJ_CKPT:-${IMU_PROJ_DIR}/imu_proj_best.pt}"
C_S_PT="${C_S_PT:-configs/constants/dip_sparse6_c_s.json}"
JOINT_LIMITS_CSV="${JOINT_LIMITS_CSV:-configs/constants/joint_angle_limits.csv}"
COMBO_PRIOR_PT="${COMBO_PRIOR_PT:-configs/constants/combo_prior_stats.csv}"

if [ "${SKIP_DATA_PREP:-0}" != "1" ]; then
  OUT_DIR="${DATASET_DIR}" bash scripts/prepare_dip.sh
fi

if [ "${SKIP_PRETRAIN:-0}" != "1" ] && [ -f scripts/pretrain_imuproj.sh ]; then
  DATASET_DIR="${DATASET_DIR}" OUT_DIR="${IMU_PROJ_DIR}" bash scripts/pretrain_imuproj.sh
fi

DATASET_DIR="${DATASET_DIR}" \
IMU_PROJ_CKPT="${IMU_PROJ_CKPT}" \
C_S_PT="${C_S_PT}" \
JOINT_LIMITS_CSV="${JOINT_LIMITS_CSV}" \
COMBO_PRIOR_PT="${COMBO_PRIOR_PT}" \
bash scripts/train_mocap_main.sh

DATASET_DIR="${DATASET_DIR}" \
IMU_PROJ_CKPT="${IMU_PROJ_CKPT}" \
C_S_PT="${C_S_PT}" \
JOINT_LIMITS_CSV="${JOINT_LIMITS_CSV}" \
COMBO_PRIOR_PT="${COMBO_PRIOR_PT}" \
bash scripts/eval_mocap_main.sh

DATASET_DIR="${DATASET_DIR}" \
IMU_PROJ_CKPT="${IMU_PROJ_CKPT}" \
C_S_PT="${C_S_PT}" \
JOINT_LIMITS_CSV="${JOINT_LIMITS_CSV}" \
COMBO_PRIOR_PT="${COMBO_PRIOR_PT}" \
bash scripts/run_sparse_reasoning.sh

DATASET_DIR="${DATASET_DIR}" \
IMU_PROJ_CKPT="${IMU_PROJ_CKPT}" \
C_S_PT="${C_S_PT}" \
JOINT_LIMITS_CSV="${JOINT_LIMITS_CSV}" \
COMBO_PRIOR_PT="${COMBO_PRIOR_PT}" \
bash scripts/run_placement_mode.sh
python -m src.export_results --root outputs
