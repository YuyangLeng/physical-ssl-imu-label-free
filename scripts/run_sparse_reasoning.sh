#!/usr/bin/env bash
set -euo pipefail

DATASET_DIR="${DATASET_DIR:-/workspace/datasets/dip_imu/converted_sparse6_belly_pelvis}"
IMU_PROJ_CKPT="${IMU_PROJ_CKPT:-outputs/pretrain/imuproj_dip_sparse6_1024w/imu_proj_best.pt}"
C_S_PT="${C_S_PT:-configs/constants/dip_sparse6_c_s.json}"
JOINT_LIMITS_CSV="${JOINT_LIMITS_CSV:-configs/constants/joint_angle_limits.csv}"
COMBO_PRIOR_PT="${COMBO_PRIOR_PT:-configs/constants/combo_prior_stats.csv}"

for VARIANT in full no_mvtk no_uncertainty; do
  python -m src.train \
    --config configs/mocap_dip.yaml \
    --experiment sparse_reasoning \
    --variant "${VARIANT}" \
    --sensor_set six \
    --placement_mode known \
    --seed "${SEED:-0}" \
    --override "paths.dataset_dir=${DATASET_DIR}" \
    --override "paths.imu_proj_ckpt=${IMU_PROJ_CKPT}" \
    --override "paths.c_s_pt=${C_S_PT}" \
    --override "paths.joint_limits_csv=${JOINT_LIMITS_CSV}" \
    --override "paths.combo_prior_pt=${COMBO_PRIOR_PT}" \
    ${PHYS_SSL_DRY_RUN:+--dry_run}
  python -m src.evaluate \
    --config configs/mocap_dip.yaml \
    --experiment sparse_reasoning \
    --variant "${VARIANT}" \
    --sensor_set six \
    --placement_mode known \
    --seed "${SEED:-0}" \
    --override "paths.dataset_dir=${DATASET_DIR}" \
    --override "paths.imu_proj_ckpt=${IMU_PROJ_CKPT}" \
    --override "paths.c_s_pt=${C_S_PT}" \
    --override "paths.joint_limits_csv=${JOINT_LIMITS_CSV}" \
    --override "paths.combo_prior_pt=${COMBO_PRIOR_PT}"
done
