import pytest


def test_attach_orientation_if_torch_available():
    torch = pytest.importorskip("torch")
    from src.physics.sensor_attachment import attach_orientation

    eye = torch.eye(3).reshape(1, 3, 3)
    out = attach_orientation(eye, eye)
    assert torch.allclose(out, eye)
