"""Actor-weight summaries for PPO, SAC, and TD3.

Only the policy (actor) tensors are kept. Critics and target networks are
left out so the three algorithms can be compared on the network that acts.
"""

from __future__ import annotations

import math
from typing import Mapping

import torch

# PPO stores the actor in the shared extractor. SAC and TD3 nest it under ``actor``.
ACTOR_PREFIXES: dict[str, tuple[str, ...]] = {
    "ppo": ("mlp_extractor.policy_net.", "action_net.", "log_std"),
    "sac": ("actor.",),
    "td3": ("actor.",),
}


def select_actor(
    state: Mapping[str, torch.Tensor], prefixes: tuple[str, ...]
) -> dict[str, torch.Tensor]:
    """Clone the actor tensors whose names match ``prefixes``."""
    selected: dict[str, torch.Tensor] = {}
    for name, value in state.items():
        if "target" in name:
            continue
        if not any(name == prefix or name.startswith(prefix) for prefix in prefixes):
            continue
        if not value.is_floating_point():
            continue
        selected[name] = value.detach().cpu().float().clone()
    if not selected:
        known = ", ".join(sorted(state))
        raise KeyError(f"no actor weights matched {prefixes}; keys: {known}")
    return selected


def layer_rows(tensors: Mapping[str, torch.Tensor]) -> list[dict[str, float | int | list[int] | str]]:
    """Per-tensor shape and magnitude."""
    rows: list[dict[str, float | int | list[int] | str]] = []
    for name in sorted(tensors):
        values = tensors[name].detach().cpu().float()
        flat = values.reshape(-1)
        rows.append(
            {
                "name": name,
                "shape": [int(size) for size in values.shape],
                "numel": int(flat.numel()),
                "mean": float(flat.mean()),
                "std": float(flat.std(unbiased=False)),
                "l2": float(torch.linalg.vector_norm(flat)),
                "max_abs": float(flat.abs().max()),
            }
        )
    return rows


def actor_change(
    before: Mapping[str, torch.Tensor], after: Mapping[str, torch.Tensor]
) -> dict[str, float]:
    """L2 movement of the actor from ``before`` to ``after``."""
    keys = sorted(set(before) & set(after))
    if not keys or len(keys) != len(before) or len(keys) != len(after):
        raise ValueError("actor snapshots do not contain the same tensors")
    delta_sq = 0.0
    base_sq = 0.0
    final_sq = 0.0
    numel = 0
    for key in keys:
        initial = before[key].detach().cpu().float().reshape(-1)
        trained = after[key].detach().cpu().float().reshape(-1)
        delta_sq += float(torch.sum((trained - initial) ** 2))
        base_sq += float(torch.sum(initial**2))
        final_sq += float(torch.sum(trained**2))
        numel += int(trained.numel())
    init_l2 = math.sqrt(base_sq)
    delta_l2 = math.sqrt(delta_sq)
    return {
        "numel": float(numel),
        "init_l2": init_l2,
        "final_l2": math.sqrt(final_sq),
        "delta_l2": delta_l2,
        "relative_delta": delta_l2 / (init_l2 + 1e-8),
    }
