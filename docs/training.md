# Training

The main training command is:

```bash
python -m src.train --config configs/mocap_dip.yaml
```

The wrapper writes:

- `config_resolved.yaml`
- `backend_command.json`
- `train_log.txt`
- training curves and summary files from the backend run

## Label-Free Training Rule

Self-supervised runs use:

- `train.use_pose_label=false`
- IMU orientation and acceleration reconstruction losses
- kinematic, frequency-spatial, range, hinge, combo, mounting, and sensor-object regularizers

GT pose may be loaded by the dataset for evaluation metrics and visualization, but it is not used as a supervised training target in the public self-supervised entrypoints.

## Hybrid Encoder

The hybrid encoder is trained in two stages:

1. `scripts/pretrain_imuproj.sh` trains the IMU projector with masked/denoising reconstruction.
2. `src.train` loads the projector checkpoint, freezes it by default, and trains the physical adapter with latent-space reconstruction.

The same pipeline can use downloaded pretrained weights through:

```bash
PRETRAINED_WEIGHTS_URL= bash scripts/download_pretrained.sh
```

## Loss Keys

The public loss dictionary uses stable keys:

- `loss_latent`
- `loss_acc`
- `loss_orientation`
- `loss_smooth`
- `loss_joint_limit`
- `loss_hinge`
- `loss_combo`
- `loss_sensor_bound`
- `loss_mount_prior`
- `loss_sensor_object_residual`
- `loss_placement_entropy`
- `loss_skeleton_beta_prior`

## Placement Candidates

Unknown placement uses `placement.candidate_joints`, where each configured sensor can have its own candidate list:

```yaml
placement:
  mode: unknown
  candidate_joints:
    sensor0: [left_wrist, right_wrist, pelvis]
    sensor1: [left_wrist, right_wrist]
    sensor2: [pelvis, left_hip, right_hip]
```

The backend converts these lists into masked placement logits, so sensors can have different candidate counts.
