"""Speculative tree verification (EAGLE-2 style).

Acceptance of a drafted token is the overlap between draft and target
distributions: sum(min(p_draft, p_target)). With a tree, the expected number of
accepted tokens follows from per-level acceptance.
"""

from __future__ import annotations


def acceptance_rate(draft_probs: list[float], target_probs: list[float]) -> float:
    """Probability of accepting the drafted token for one position."""
    if not draft_probs or len(draft_probs) != len(target_probs):
        return 0.0
    return max(0.0, min(1.0, sum(min(d, t) for d, t in zip(draft_probs, target_probs))))


def expected_accepted(per_level_acceptance: list[float]) -> float:
    """Expected accepted tokens in a chain/tree given per-depth acceptance."""
    total = 0.0
    survival = 1.0
    for p in per_level_acceptance:
        survival *= max(0.0, min(1.0, p))
        total += survival
    return total
