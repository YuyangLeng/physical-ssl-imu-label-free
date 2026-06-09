from __future__ import annotations


def attach_orientation(body_rot, mounting_rot):
    return body_rot @ mounting_rot


def attach_position(body_pos, body_rot, offset):
    return body_pos + (body_rot @ offset.unsqueeze(-1)).squeeze(-1)
