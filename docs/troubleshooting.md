# Troubleshooting

## PyTorch or CUDA is missing

Install a CUDA-enabled PyTorch build for your server. The local entrypoints can be checked with:

```bash
PHYS_SSL_DRY_RUN=1 SKIP_DATA_PREP=1 SKIP_PRETRAIN=1 bash scripts/run_story.sh
```

## Dataset path is wrong

Override the dataset path:

```bash
python -m src.train --config configs/mocap_dip.yaml --override paths.dataset_dir="${DATASET_DIR}"
```

## Evaluation writes `NA`

`src.evaluate` writes `NA` when a training summary is missing. Run training first or point the config to an output directory that contains `hybrid_summary.json`.
