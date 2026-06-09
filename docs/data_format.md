# Data Format

The public entrypoints expect a converted DIP-IMU sparse-sensor directory.

Each sequence cache should provide:

- IMU orientation for the configured sensors.
- IMU acceleration for the configured sensors.
- Pose labels for evaluation metrics and visualization.
- Sequence metadata such as name, frame count, and FPS when available.

The default six-sensor set is:

| Sensor | SMPL Joint ID | Meaning |
|---|---:|---|
| L_LowArm | 18 | left lower arm |
| R_LowArm | 19 | right lower arm |
| L_LowLeg | 4 | left lower leg |
| R_LowLeg | 5 | right lower leg |
| Head | 15 | head |
| Pelvis | 0 | pelvis |

The training entrypoints do not use GT pose as a supervised loss.
