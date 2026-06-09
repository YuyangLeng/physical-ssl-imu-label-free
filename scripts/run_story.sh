#!/usr/bin/env bash
set -euo pipefail

if [ "${SKIP_DATA_PREP:-0}" != "1" ]; then
  bash scripts/prepare_dip.sh
fi

if [ "${SKIP_PRETRAIN:-0}" != "1" ] && [ -f scripts/pretrain_imuproj.sh ]; then
  bash scripts/pretrain_imuproj.sh
fi

bash scripts/train_mocap_main.sh
bash scripts/eval_mocap_main.sh
bash scripts/run_sparse_reasoning.sh
bash scripts/run_placement_mode.sh
python -m src.export_results --root outputs
