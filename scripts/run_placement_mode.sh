#!/usr/bin/env bash
set -euo pipefail

for MODE in known unknown; do
  python -m src.train \
    --config configs/mocap_dip.yaml \
    --experiment placement_mode \
    --variant full \
    --sensor_set six \
    --placement_mode "${MODE}" \
    --seed "${SEED:-0}" \
    ${PHYS_SSL_DRY_RUN:+--dry_run}
  python -m src.evaluate \
    --config configs/mocap_dip.yaml \
    --experiment placement_mode \
    --variant full \
    --sensor_set six \
    --placement_mode "${MODE}" \
    --seed "${SEED:-0}"
done
