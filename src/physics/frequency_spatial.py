from __future__ import annotations


def low_frequency_subsample(x, factor: int):
    factor = max(1, int(factor))
    return x[:, ::factor]


def bounded_residual(raw, limit):
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("bounded_residual requires torch.") from exc
    return float(limit) * torch.tanh(raw)
