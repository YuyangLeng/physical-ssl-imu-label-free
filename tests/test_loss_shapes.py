from src.losses.loss_builder import LOSS_KEYS, stable_loss_dict


def test_stable_loss_dict_has_all_keys():
    losses = stable_loss_dict({"loss_orientation": 1.0, "loss_joint_limit": 2.0})
    assert set(losses) == set(LOSS_KEYS)
    assert losses["loss_total"] == 3.0
