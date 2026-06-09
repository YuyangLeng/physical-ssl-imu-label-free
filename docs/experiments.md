# Experiments

The repository exposes three reproducible experiment groups through config-driven entrypoints.

## Main MoCap

```bash
bash scripts/train_mocap_main.sh
bash scripts/eval_mocap_main.sh
```

This runs the full physical self-supervised MoCap configuration on the converted DIP-IMU sparse-sensor cache.

## Sparse Reasoning

```bash
bash scripts/run_sparse_reasoning.sh
```

This experiment keeps the same sparse IMU protocol and compares switch-controlled variants:

- `full`
- `no_mvtk`
- `no_uncertainty`

The comparison focuses on multi-view kinematic reasoning and uncertainty-aware inference under the same sensor observations.

## Placement Mode

```bash
bash scripts/run_placement_mode.sh
```

`known` uses configured sensor anchors. `unknown` learns over `placement.candidate_joints` without GT placement supervision.
