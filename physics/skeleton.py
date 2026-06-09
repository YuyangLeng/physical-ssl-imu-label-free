import torch


SMPL_JOINT_NAMES = [
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hand",
    "right_hand",
]

SMPL_PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]

DIP_IMU_NAMES = [
    "head",
    "spine2",
    "belly",
    "left_chest",
    "right_chest",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_wrist",
    "right_wrist",
    "left_ankle",
    "right_ankle",
]

DIP_IMU_JOINT_IDS = [15, 6, 0, 13, 14, 16, 17, 18, 19, 1, 2, 4, 5, 20, 21, 7, 8]


def default_smpl_offsets(device=None, dtype=torch.float32):
    """Approximate SMPL-like rest offsets in meters.

    DIP's released real data does not include SMPL betas or true joint
    locations. These fixed offsets give the differentiable decoder a concrete
    kinematic tree until the body-scale module is added.
    """

    offsets = torch.tensor(
        [
            [0.000, 0.000, 0.000],
            [0.090, -0.080, 0.000],
            [-0.090, -0.080, 0.000],
            [0.000, 0.120, 0.000],
            [0.000, -0.420, 0.010],
            [0.000, -0.420, 0.010],
            [0.000, 0.140, 0.000],
            [0.000, -0.430, -0.020],
            [0.000, -0.430, -0.020],
            [0.000, 0.140, 0.000],
            [0.000, -0.070, 0.100],
            [0.000, -0.070, 0.100],
            [0.000, 0.110, 0.000],
            [0.080, 0.080, 0.000],
            [-0.080, 0.080, 0.000],
            [0.000, 0.160, 0.020],
            [0.160, 0.000, 0.000],
            [-0.160, 0.000, 0.000],
            [0.260, 0.000, 0.000],
            [-0.260, 0.000, 0.000],
            [0.250, 0.000, 0.000],
            [-0.250, 0.000, 0.000],
            [0.080, 0.000, 0.000],
            [-0.080, 0.000, 0.000],
        ],
        dtype=dtype,
        device=device,
    )
    return offsets


def dip_sensor_offsets(device=None, dtype=torch.float32):
    return torch.zeros(len(DIP_IMU_JOINT_IDS), 3, dtype=dtype, device=device)


def dip_sensor_rotations(device=None, dtype=torch.float32):
    eye = torch.eye(3, dtype=dtype, device=device)
    return eye.repeat(len(DIP_IMU_JOINT_IDS), 1, 1)
