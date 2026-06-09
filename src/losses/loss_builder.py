from __future__ import annotations

from typing import Any


LOSS_KEYS = (
    "loss_total",
    "loss_latent",
    "loss_acc",
    "loss_gyro",
    "loss_orientation",
    "loss_smooth",
    "loss_joint_limit",
    "loss_hinge",
    "loss_sensor_bound",
    "loss_mount_prior",
    "loss_sensor_object_residual",
    "loss_placement_entropy",
)


def _zero_like_reference(reference: Any) -> Any:
    if reference is not None and hasattr(reference, "new_tensor"):
        return reference.new_tensor(0.0)
    return 0.0


def stable_loss_dict(losses: dict[str, Any] | None = None, reference: Any = None) -> dict[str, Any]:
    """Return all public loss keys, using zero for disabled/missing terms."""

    losses = losses or {}
    zero = _zero_like_reference(reference)
    out = {key: losses.get(key, zero) for key in LOSS_KEYS}
    if "loss_total" not in losses:
        total = zero
        for key in LOSS_KEYS:
            if key != "loss_total":
                total = total + out[key]
        out["loss_total"] = total
    return out


def map_hybrid_train_energy(train_energy: dict[str, float]) -> dict[str, float]:
    """Map current hybrid script log keys to the public loss dictionary."""

    mapped = {
        "loss_total": train_energy.get("loss_total", 0.0),
        "loss_latent": train_energy.get("loss_latent", train_energy.get("latent_loss", 0.0)),
        "loss_acc": train_energy.get("loss_raw_acc", train_energy.get("e_acc", 0.0)),
        "loss_gyro": 0.0,
        "loss_orientation": train_energy.get("loss_raw_ori", train_energy.get("e_ori", 0.0)),
        "loss_smooth": train_energy.get("loss_constraint_temp", train_energy.get("e_temp", 0.0)),
        "loss_joint_limit": train_energy.get("loss_constraint_range", train_energy.get("e_range", 0.0)),
        "loss_hinge": train_energy.get("loss_constraint_hinge", train_energy.get("e_hinge", 0.0)),
        "loss_sensor_bound": train_energy.get("loss_sensor_object_prior", 0.0),
        "loss_mount_prior": train_energy.get("loss_mount_prior", 0.0),
        "loss_sensor_object_residual": train_energy.get("loss_sensor_object_prior", 0.0),
        "loss_placement_entropy": 0.0,
    }
    return stable_loss_dict(mapped)
