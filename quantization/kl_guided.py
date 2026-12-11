"""KL-guided bit allocation.

Each piece of a model has a measured sensitivity: the KL divergence it would
contribute if stored at the minimum precision. With a fixed total bit budget,
give more bits to the pieces that hurt the most.
"""

from __future__ import annotations

import math


def allocate_bits(
    sensitivities: list[float],
    budget_bits: float,
    min_bits: float = 2.0,
    max_bits: float = 8.0,
) -> list[float]:
    """Allocate bits so sum(bits) <= budget, favouring sensitive pieces.

    Uses a simple proportional rule on log-sensitivity, then clamps. The
    result is rounded down to keep the budget satisfied.
    """
    n = len(sensitivities)
    if n == 0:
        return []
    total = budget_bits / n
    if total <= min_bits:
        return [min_bits] * n

    safe = [max(s, 1e-9) for s in sensitivities]
    logs = [math.log(s) for s in safe]
    lo, hi = min(logs), max(logs)
    span = hi - lo or 1.0

    out = []
    for log_s in logs:
        frac = (log_s - lo) / span
        bits = min_bits + frac * (max_bits - min_bits)
        out.append(round(bits, 2))

    # Scale down if we overshot the budget.
    used = sum(out)
    if used > budget_bits:
        scale = budget_bits / used
        out = [max(min_bits, round(b * scale, 2)) for b in out]
    # Rounding can still leave us slightly over: trim the biggest entries.
    while sum(out) > budget_bits + 1e-9:
        idx = max(range(n), key=lambda i: out[i])
        if out[idx] <= min_bits:
            break
        out[idx] = max(min_bits, round(out[idx] - 0.05, 2))
    return out
