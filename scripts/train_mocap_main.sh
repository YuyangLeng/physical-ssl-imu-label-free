#!/usr/bin/env bash
set -euo pipefail

python -m src.train \
  --config configs/mocap_dip.yaml \
  --experiment main_mocap \
  --variant full \
  --sensor_set six \
  --placement_mode known \
  --split standard \
  --seed "${SEED:-0}" \
  ${PHYS_SSL_DRY_RUN:+--dry_run}
