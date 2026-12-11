"""Randomized Hadamard transform (Turbo4-style block-128 rotation).

The transform spreads outliers across a block before quantization, which lowers
the error of 4-bit codes. This is the in-place fast Walsh-Hadamard transform.
"""

from __future__ import annotations

import math


def fwht(x: list[float]) -> list[float]:
    """In-place fast Walsh-Hadamard transform. Length must be a power of two."""
    n = len(x)
    if n & (n - 1):
        raise ValueError("length must be a power of two")
    out = list(x)
    h = 1
    while h < n:
        for i in range(0, n, h * 2):
            for j in range(i, i + h):
                a, b = out[j], out[j + h]
                out[j], out[j + h] = a + b, a - b
        h *= 2
    return out


def normalize(x: list[float]) -> list[float]:
    """Orthonormal Hadamard: divide by sqrt(n) so norm is preserved."""
    n = len(x)
    return [v / math.sqrt(n) for v in fwht(x)]
