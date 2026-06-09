from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SensorSet:
    name: str
    sensor_names: tuple[str, ...]
    smpl_joint_ids: tuple[int, ...]
    status: str = "supported"

    @property
    def num_sensors(self) -> int:
        return len(self.sensor_names)


SENSOR_SETS: dict[str, SensorSet] = {
    "six": SensorSet(
        name="six",
        sensor_names=("L_LowArm", "R_LowArm", "L_LowLeg", "R_LowLeg", "Head", "Pelvis"),
        smpl_joint_ids=(18, 19, 4, 5, 15, 0),
        status="supported",
    ),
    "three": SensorSet(
        name="three",
        sensor_names=("L_LowArm", "R_LowArm", "Pelvis"),
        smpl_joint_ids=(18, 19, 0),
        status="configured",
    ),
    "two": SensorSet(
        name="two",
        sensor_names=("L_LowArm", "R_LowArm"),
        smpl_joint_ids=(18, 19),
        status="configured",
    ),
}


def get_sensor_set(name: str) -> SensorSet:
    try:
        return SENSOR_SETS[name]
    except KeyError as exc:
        raise KeyError(f"Unknown sensor_set={name!r}. Available: {sorted(SENSOR_SETS)}") from exc


def public_sensor_status(name: str) -> str:
    return get_sensor_set(name).status
