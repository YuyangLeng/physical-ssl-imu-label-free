import torch

from physics.rotations import axis_angle_to_matrix
from physics.skeleton import SMPL_PARENTS, default_smpl_offsets


def forward_kinematics(local_rot, offsets=None, root_pos=None, parents=SMPL_PARENTS):
    """Differentiable FK for an SMPL-style kinematic tree.

    Args:
        local_rot: [..., J, 3, 3] local joint rotations.
        offsets: [J, 3] rest offsets from parent to child in parent frame.
        root_pos: [..., 3] optional root translation.
    Returns:
        joint_pos: [..., J, 3]
        joint_rot: [..., J, 3, 3]
    """

    if local_rot.shape[-3] != len(parents):
        raise ValueError(f"Expected {len(parents)} joints, got {local_rot.shape[-3]}")
    if offsets is None:
        offsets = default_smpl_offsets(local_rot.device, local_rot.dtype)
    if root_pos is None:
        root_pos = torch.zeros(*local_rot.shape[:-3], 3, device=local_rot.device, dtype=local_rot.dtype)
    if offsets.ndim == 2:
        offsets = offsets.to(device=local_rot.device, dtype=local_rot.dtype)
    elif offsets.ndim == 3:
        offsets = offsets.to(device=local_rot.device, dtype=local_rot.dtype)
        extra = len(local_rot.shape[:-3]) - 1
        offsets = offsets.reshape(offsets.shape[0], *([1] * extra), offsets.shape[-2], offsets.shape[-1])
        offsets = offsets.expand(*local_rot.shape[:-3], offsets.shape[-2], offsets.shape[-1])
    else:
        raise ValueError(f"Expected offsets shape [J,3] or [B,J,3], got {tuple(offsets.shape)}")

    global_pos = []
    global_rot = []
    for j, parent in enumerate(parents):
        if parent == -1:
            rot_j = local_rot[..., j, :, :]
            pos_j = root_pos
        else:
            parent_rot = global_rot[parent]
            parent_pos = global_pos[parent]
            offset = offsets[j].expand(*parent_pos.shape[:-1], 3) if offsets.ndim == 2 else offsets[..., j, :]
            pos_j = parent_pos + (parent_rot @ offset.unsqueeze(-1)).squeeze(-1)
            rot_j = parent_rot @ local_rot[..., j, :, :]
        global_pos.append(pos_j)
        global_rot.append(rot_j)
    return torch.stack(global_pos, dim=-2), torch.stack(global_rot, dim=-3)


def smpl_axis_angle_fk(pose_axis_angle, offsets=None, root_pos=None):
    if pose_axis_angle.shape[-1] == 72:
        pose_axis_angle = pose_axis_angle.reshape(*pose_axis_angle.shape[:-1], 24, 3)
    if pose_axis_angle.shape[-2:] != (24, 3):
        raise ValueError(f"Expected pose shape [..., 24, 3] or [..., 72], got {pose_axis_angle.shape}")
    local_rot = axis_angle_to_matrix(pose_axis_angle)
    return forward_kinematics(local_rot, offsets=offsets, root_pos=root_pos)
