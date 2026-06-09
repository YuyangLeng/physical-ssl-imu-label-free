import pytest


def test_second_difference_if_torch_available():
    torch = pytest.importorskip("torch")
    from src.physics.imu_kinematics import second_difference

    x = torch.zeros(2, 5, 6, 3)
    acc = second_difference(x, fps=60)
    assert tuple(acc.shape) == (2, 3, 6, 3)
