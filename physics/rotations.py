import torch


def skew(v):
    zero = torch.zeros_like(v[..., 0])
    return torch.stack(
        (
            zero,
            -v[..., 2],
            v[..., 1],
            v[..., 2],
            zero,
            -v[..., 0],
            -v[..., 1],
            v[..., 0],
            zero,
        ),
        dim=-1,
    ).reshape(*v.shape[:-1], 3, 3)


def axis_angle_to_matrix(axis_angle, eps=1e-8):
    angle = torch.linalg.norm(axis_angle, dim=-1, keepdim=True)
    axis = axis_angle / angle.clamp_min(eps)
    k = skew(axis)
    eye = torch.eye(3, dtype=axis_angle.dtype, device=axis_angle.device)
    eye = eye.reshape((1,) * (axis_angle.ndim - 1) + (3, 3))
    sin = torch.sin(angle)[..., None]
    cos = torch.cos(angle)[..., None]
    rot = eye + sin * k + (1.0 - cos) * (k @ k)

    small = angle[..., 0] < 1e-4
    if small.any():
        k_raw = skew(axis_angle)
        rot_small = eye + k_raw + 0.5 * (k_raw @ k_raw)
        rot = torch.where(small[..., None, None], rot_small, rot)
    return rot


def check_rotation_matrix(rot, atol=1e-4):
    eye = torch.eye(3, dtype=rot.dtype, device=rot.device)
    err = (rot.transpose(-1, -2) @ rot - eye).abs().amax()
    det_err = (torch.linalg.det(rot) - 1.0).abs().amax()
    return err.item() < atol and det_err.item() < atol
