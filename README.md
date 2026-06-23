# Physical Self-Supervised IMU Motion Capture

This repository implements physical self-supervised learning for sparse-IMU human motion capture. The model predicts SMPL-compatible joint rotations from wearable IMU streams and is trained through an Auto-Adaptive Physics Decoder, probabilistic frequency-spatial constraints, a Multi-View Kinematic Tree, and an uncertainty-aware formulation.

Pose annotations are used for evaluation metrics and visualization. The training entrypoints optimize IMU reconstruction and physical constraints rather than a supervised pose regression loss.

## Installation

```bash
conda env create -f environment.yml
conda activate phys-ssl-imu
```

or:

```bash
pip install -r requirements.txt
```

Install the CUDA-enabled PyTorch build that matches your server if the default wheel is not suitable.

## Data Preparation

Convert raw DIP-IMU files:

```bash
RAW_DIR=/workspace/datasets/dip_imu/DIP_IMU \
OUT_DIR=/workspace/datasets/dip_imu/converted_sparse6_belly_pelvis \
bash scripts/prepare_dip.sh
```

The default dataset path is:

```text
/workspace/datasets/dip_imu/converted_sparse6_belly_pelvis
```

The repository includes frozen calibration and regularization constants under `pretrained/`:

```text
pretrained/dip_sparse6_c_s.json
pretrained/joint_angle_limits.csv
pretrained/combo_prior_stats.csv
```

Override paths from the command line:

```bash
python -m src.train \
  --config configs/mocap_dip.yaml \
  --override paths.dataset_dir="${DATASET_DIR}" \
  --override paths.c_s_pt=pretrained/dip_sparse6_c_s.json \
  --override paths.joint_limits_csv=pretrained/joint_angle_limits.csv \
  --override paths.combo_prior_pt=pretrained/combo_prior_stats.csv
```

## Pretrained Weights

The training pipeline can load hosted pretrained checkpoints:

```bash
PRETRAINED_WEIGHTS_URL= \
PRETRAINED_WEIGHTS_DIR=pretrained \
bash scripts/download_pretrained.sh
```

Then point the config to the downloaded file:

```bash
python -m src.train \
  --config configs/mocap_dip.yaml \
  --override paths.imu_proj_ckpt=pretrained/imu_proj_best.pt
```

## Step-by-Step Usage

1. Prepare the converted IMU cache.
2. Pretrain or download the IMU projector.
3. Train the physical adapter.
4. Evaluate pose and virtual-IMU reconstruction metrics.
5. Export tables and visualizations.

Run the full command sequence:

```bash
RAW_DIR=/workspace/datasets/dip_imu/DIP_IMU \
DATASET_DIR=/workspace/datasets/dip_imu/converted_sparse6_belly_pelvis \
bash scripts/run_story.sh
```

Run a configuration-only check:

```bash
PHYS_SSL_DRY_RUN=1 SKIP_DATA_PREP=1 SKIP_PRETRAIN=1 bash scripts/run_story.sh
```

Expected aggregate outputs:

```text
outputs/summary_all.csv
outputs/main_mocap_table.csv
outputs/sparse_reasoning_table.csv
outputs/placement_mode_table.csv
```

## IMUProj Pretraining

Train IMUProj from scratch:

```bash
DATASET_DIR=/workspace/datasets/dip_imu/converted_sparse6_belly_pelvis \
OUT_DIR=outputs/pretrain/imuproj_dip_sparse6_1024w \
bash scripts/pretrain_imuproj.sh
```

This writes:

```text
outputs/pretrain/imuproj_dip_sparse6_1024w/imu_proj_best.pt
```

## Physical Adapter Training

Train with frozen IMUProj and latent-space reconstruction:

```bash
python -m src.train \
  --config configs/mocap_dip.yaml \
  --override paths.dataset_dir=/workspace/datasets/dip_imu/converted_sparse6_belly_pelvis \
  --override paths.imu_proj_ckpt=outputs/pretrain/imuproj_dip_sparse6_1024w/imu_proj_best.pt \
  --override paths.c_s_pt=pretrained/dip_sparse6_c_s.json \
  --override paths.joint_limits_csv=pretrained/joint_angle_limits.csv \
  --override paths.combo_prior_pt=pretrained/combo_prior_stats.csv
```

## Main Training

```bash
DATASET_DIR=/workspace/datasets/dip_imu/converted_sparse6_belly_pelvis \
IMU_PROJ_CKPT=outputs/pretrain/imuproj_dip_sparse6_1024w/imu_proj_best.pt \
C_S_PT=pretrained/dip_sparse6_c_s.json \
JOINT_LIMITS_CSV=pretrained/joint_angle_limits.csv \
COMBO_PRIOR_PT=pretrained/combo_prior_stats.csv \
bash scripts/train_mocap_main.sh
```

Evaluate the same run:

```bash
DATASET_DIR=/workspace/datasets/dip_imu/converted_sparse6_belly_pelvis \
IMU_PROJ_CKPT=outputs/pretrain/imuproj_dip_sparse6_1024w/imu_proj_best.pt \
C_S_PT=pretrained/dip_sparse6_c_s.json \
JOINT_LIMITS_CSV=pretrained/joint_angle_limits.csv \
COMBO_PRIOR_PT=pretrained/combo_prior_stats.csv \
bash scripts/eval_mocap_main.sh
```

Outputs are written to:

```text
outputs/main_mocap/dip/full/six/known/seed_0/
```

## Sparse Reasoning Experiment

The sparse reasoning experiment compares the full sparse-IMU setting with switch-controlled variants for multi-view kinematic reasoning and uncertainty-aware inference:

```bash
bash scripts/run_sparse_reasoning.sh
```

This writes:

```text
outputs/sparse_reasoning_table.csv
outputs/sparse_reasoning/angular_error_by_variant.png
```

## Configuration Switches

The main entrypoint is config-driven. Common switches include:

- `physics.use_frequency_spatial_constraint`
- `physics.use_sensor_relative_motion`
- `physics.use_multiview_tree`
- `uncertainty.enabled`
- `model.freeze_imu_proj`
- `placement.mode`
- `features.sensor_object_disentangle`
- `features.acc_compensation`
- `model.use_skeleton_beta`

## Sensor Placement

Known placement uses fixed sensor-to-joint anchors. Unknown placement learns a distribution over candidate joints without pose or placement supervision in the training loss:

```bash
bash scripts/run_placement_mode.sh
```

Candidate joints are configured as `sensor_id -> candidate joints`:

```yaml
placement:
  mode: unknown
  candidate_joints:
    sensor0: [left_wrist, right_wrist, pelvis]
    sensor1: [left_wrist, right_wrist]
    sensor2: [pelvis, left_hip, right_hip]
```

Each sensor id should match the sensor key in the converted dataset. Candidate values can be SMPL joint names or joint ids following the SMPL joint order used by `physics/skeleton.py`.

## Visualization

Export SMPL-compatible prediction tensors from a run:

```bash
python scripts/visualize_smpl_predictions.py \
  --run_dir outputs/main_mocap/dip/full/six/known/seed_0 \
  --frame 0
```

The visualizer writes mesh or skeleton artifacts depending on which SMPL assets are available in the environment.

## Documentation

- [Data format](docs/data_format.md)
- [Training](docs/training.md)
- [Experiments](docs/experiments.md)
- [Troubleshooting](docs/troubleshooting.md)

## Citation

Please cite the accompanying paper when using this repository for research.
