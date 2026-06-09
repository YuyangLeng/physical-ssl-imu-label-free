#!/usr/bin/env bash
set -euo pipefail

for VARIANT in full no_mvtk no_uncertainty; do
  python -m src.train \
    --config configs/mocap_dip.yaml \
    --experiment sparse_reasoning \
    --variant "${VARIANT}" \
    --sensor_set six \
    --placement_mode known \
    --seed "${SEED:-0}" \
    ${PHYS_SSL_DRY_RUN:+--dry_run}
  python -m src.evaluate \
    --config configs/mocap_dip.yaml \
    --experiment sparse_reasoning \
    --variant "${VARIANT}" \
    --sensor_set six \
    --placement_mode known \
    --seed "${SEED:-0}"
done
