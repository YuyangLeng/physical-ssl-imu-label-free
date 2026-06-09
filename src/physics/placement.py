from __future__ import annotations


def known_placement_prob(num_sensors: int, num_candidates: int = 1):
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("known_placement_prob requires torch.") from exc
    prob = torch.zeros(num_sensors, num_candidates)
    prob[:, 0] = 1.0
    return prob


def placement_from_logits(logits, temperature: float = 1.0, hard: bool = True):
    try:
        import torch.nn.functional as F
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("placement_from_logits requires torch.") from exc
    return F.gumbel_softmax(logits, tau=float(temperature), hard=bool(hard), dim=-1)


def build_placement_outputs(mode: str, anchor_ids, candidate_anchor_ids=None, logits=None, temperature=1.0, hard=True):
    if mode == "known":
        prob = known_placement_prob(len(anchor_ids), 1)
        return {
            "placement_mode": "known",
            "placement_logits": None,
            "placement_prob": prob,
            "anchor_ids": anchor_ids,
            "candidate_anchor_ids": candidate_anchor_ids,
        }
    if mode == "unknown":
        if logits is None:
            raise ValueError("Unknown placement mode requires placement logits.")
        return {
            "placement_mode": "unknown",
            "placement_logits": logits,
            "placement_prob": placement_from_logits(logits, temperature=temperature, hard=hard),
            "anchor_ids": None,
            "candidate_anchor_ids": candidate_anchor_ids,
        }
    raise ValueError(f"Unknown placement mode: {mode}")
