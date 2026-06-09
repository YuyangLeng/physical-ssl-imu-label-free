from __future__ import annotations


def second_difference(x, fps: float):
    return (x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2]) * float(fps) ** 2


def sensor_frame_acceleration(acc_world, r_ws, gravity=None, subtract_gravity: bool = True):
    if gravity is not None:
        view = (1,) * (acc_world.ndim - 1) + (3,)
        g = gravity.to(device=acc_world.device, dtype=acc_world.dtype).reshape(view)
        acc_world = acc_world - g if subtract_gravity else acc_world + g
    return (r_ws.transpose(-1, -2) @ acc_world.unsqueeze(-1)).squeeze(-1)
