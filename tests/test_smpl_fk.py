import pytest


def test_smpl_fk_shape_if_torch_available():
    torch = pytest.importorskip("torch")
    from physics.smpl_fk import smpl_axis_angle_fk

    pose = torch.zeros(1, 5, 24, 3)
    pos, rot = smpl_axis_angle_fk(pose)
    assert tuple(pos.shape) == (1, 5, 24, 3)
    assert tuple(rot.shape) == (1, 5, 24, 3, 3)
