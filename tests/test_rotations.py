import pytest


def test_axis_angle_identity_if_torch_available():
    torch = pytest.importorskip("torch")
    from physics.rotations import axis_angle_to_matrix, check_rotation_matrix

    rot = axis_angle_to_matrix(torch.zeros(2, 3))
    assert tuple(rot.shape) == (2, 3, 3)
    assert check_rotation_matrix(rot)
