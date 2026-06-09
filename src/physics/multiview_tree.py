from __future__ import annotations


def chain_to_root(parents: list[int] | tuple[int, ...], joint_id: int) -> list[int]:
    chain = []
    j = int(joint_id)
    while j >= 0:
        chain.append(j)
        j = int(parents[j])
    return chain


def build_sensor_chains(parents, sensor_joint_ids):
    return {int(joint_id): chain_to_root(parents, int(joint_id)) for joint_id in sensor_joint_ids}
