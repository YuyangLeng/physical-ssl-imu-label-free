from __future__ import annotations

from dataclasses import dataclass
from typing import Any


PUBLIC_OUTPUT_KEYS = (
    "pose_6d",
    "pose_rotmat",
    "root_pos",
    "root_rot",
    "shape",
    "placement_mode",
    "placement_logits",
    "placement_prob",
    "anchor_ids",
    "candidate_anchor_ids",
    "sensor_delta_pos",
    "sensor_delta_rot",
    "virtual_acc",
    "virtual_gyro",
    "virtual_orientation",
    "z_input",
    "z_recon",
)


@dataclass
class PhysSSLForwardOutput:
    """Stable public forward contract.

    Existing research models may return richer dictionaries. This adapter
    normalizes them into the keys documented in README/docs.
    """

    values: dict[str, Any]

    @classmethod
    def empty(cls, placement_mode: str = "known") -> "PhysSSLForwardOutput":
        out = {key: None for key in PUBLIC_OUTPUT_KEYS}
        out["placement_mode"] = placement_mode
        return cls(out)

    def update(self, **kwargs: Any) -> "PhysSSLForwardOutput":
        for key, value in kwargs.items():
            if key not in PUBLIC_OUTPUT_KEYS:
                raise KeyError(f"Unknown public output key: {key}")
            self.values[key] = value
        return self

    def as_dict(self) -> dict[str, Any]:
        return dict(self.values)


class PhysSSLModel:
    """Thin public wrapper around the current research implementation.

    The training path lives in `scripts/`; this wrapper exposes the stable
    forward contract used by downstream users and tests.
    """

    def __init__(self, backend: Any | None = None, placement_mode: str = "known"):
        self.backend = backend
        self.placement_mode = placement_mode

    def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
        if self.backend is None:
            return PhysSSLForwardOutput.empty(self.placement_mode).as_dict()
        raw = self.backend(batch)
        output = PhysSSLForwardOutput.empty(self.placement_mode)
        for key in PUBLIC_OUTPUT_KEYS:
            if isinstance(raw, dict) and key in raw:
                output.values[key] = raw[key]
        return output.as_dict()
