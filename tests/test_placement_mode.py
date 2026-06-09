import pytest

from src.data.sensor_sets import get_sensor_set
from src.models.phys_ssl_model import PUBLIC_OUTPUT_KEYS, PhysSSLModel


def test_known_sensor_set():
    sensors = get_sensor_set("six")
    assert sensors.num_sensors == 6
    assert sensors.smpl_joint_ids == (18, 19, 4, 5, 15, 0)


def test_public_model_output_contract():
    out = PhysSSLModel(placement_mode="known").forward({})
    assert set(out) == set(PUBLIC_OUTPUT_KEYS)
    assert out["placement_mode"] == "known"


def test_known_placement_prob_if_torch_available():
    torch = pytest.importorskip("torch")
    from src.physics.placement import known_placement_prob

    prob = known_placement_prob(6, 1)
    assert tuple(prob.shape) == (6, 1)
    assert torch.allclose(prob.sum(dim=-1), torch.ones(6))
