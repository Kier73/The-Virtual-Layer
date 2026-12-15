"""GTN-Directed Zero-Float Module: `gtn_actions_fwht_verifier` (domain: `math_lean`).

Directed prompt: prove fwht parseval isometry in lean theorem
GTN route digest: 3246ea0d6cfe0cd3
Bound EG2 GTN SHA-256: c2a1c3e629e903b0e3cadf687e0fea22308640cd7d3fc8eeb9551ec999eb1df9
"""

from __future__ import annotations

from typing import Sequence

GTN_DOMAIN = 'math_lean'
GTN_ROUTE_DIGEST = '3246ea0d6cfe0cd3'
GTN_BASE_SHA256 = 'c2a1c3e629e903b0e3cadf687e0fea22308640cd7d3fc8eeb9551ec999eb1df9'

def fwht8_int(vec: Sequence[int]) -> list[int]:
    """Multiplier-free Sylvester FWHT_8 over Z (satisfies ||H_8 x||^2 = 8 ||x||^2)."""
    if len(vec) != 8:
        raise ValueError("fwht8_int requires exactly 8 integers")
    out = [int(v) for v in vec]
    h = 1
    while h < 8:
        step = h << 1
        for i in range(0, 8, step):
            for j in range(i, i + h):
                a, b = out[j], out[j + h]
                out[j] = a + b
                out[j + h] = a - b
        h = step
    return out

def verify_parseval_and_involution(vec: Sequence[int]) -> dict[str, int | bool]:
    """Check exact integer Parseval isometry and involution H_8(H_8(x)) = 8x."""
    y = fwht8_int(vec)
    z = fwht8_int(y)
    norm_x = sum(int(v) * int(v) for v in vec)
    norm_y = sum(int(v) * int(v) for v in y)
    return {
        "parseval_exact": norm_y == 8 * norm_x,
        "involution_exact": z == [8 * int(v) for v in vec],
        "norm_x_sq": norm_x,
        "norm_y_sq": norm_y,
    }
