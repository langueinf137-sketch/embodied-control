"""Phase 20 paired non-parametric statistical utilities (Wilson CI, McNemar, Wilcoxon)."""

from __future__ import annotations

import math
from typing import Sequence

PHASE20_BLIND_SEED_MIN_INCLUSIVE: int = 9000
PHASE20_PRE_UNASSIGN_DRAIN_S: float = 35.0


def assert_phase20_blind_seeds(seeds: Sequence[int]) -> list[int]:
    """Ensure blind evaluation seeds are unique, non-empty, and strictly >= 9000."""
    seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("Phase 20 blind seed list must be non-empty.")
    if len(set(seed_list)) != len(seed_list):
        raise ValueError("Phase 20 blind seed list contains duplicates.")
    if min(seed_list) < PHASE20_BLIND_SEED_MIN_INCLUSIVE:
        raise ValueError(
            f"Blind seed {min(seed_list)} violates >= {PHASE20_BLIND_SEED_MIN_INCLUSIVE} firewall."
        )
    return seed_list


def wilson_ci_95(successes: int, total: int, z: float = 1.959963984540054) -> dict[str, float]:
    """Compute exact 95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        raise ValueError("total must be positive.")
    if successes < 0 or successes > total:
        raise ValueError("successes must be in [0, total].")
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half_width = (z / denom) * math.sqrt((p * (1.0 - p)) / total + (z * z) / (4.0 * total * total))
    return {
        "rate": round(p, 6),
        "ci_low": round(max(0.0, center - half_width), 6),
        "ci_high": round(min(1.0, center + half_width), 6),
    }


def mcnemar_exact_two_sided(arm_a_success: Sequence[int], arm_b_success: Sequence[int]) -> dict[str, float | int]:
    """Compute exact two-sided McNemar test on paired binary outcomes."""
    if len(arm_a_success) != len(arm_b_success) or not arm_a_success:
        raise ValueError("Paired binary sequences must be non-empty and equal length.")
    n11 = n10 = n01 = n00 = 0
    for a_val, b_val in zip(arm_a_success, arm_b_success):
        a = int(bool(a_val))
        b = int(bool(b_val))
        if a == 1 and b == 1:
            n11 += 1
        elif a == 1 and b == 0:
            n10 += 1
        elif a == 0 and b == 1:
            n01 += 1
        else:
            n00 += 1
    discordant = n10 + n01
    if discordant == 0:
        p_val = 1.0
    else:
        k = min(n10, n01)
        tail = sum(math.comb(discordant, i) for i in range(0, k + 1)) / (2.0 ** discordant)
        p_val = min(1.0, 2.0 * tail)
    return {
        "n11": n11,
        "n10_a_only": n10,
        "n01_b_only": n01,
        "n00": n00,
        "discordant": discordant,
        "p_value": round(p_val, 8),
    }


def wilcoxon_signed_rank(arm_a_errors: Sequence[float], arm_b_errors: Sequence[float]) -> dict[str, float | int]:
    """Compute paired Wilcoxon signed-rank statistic on (arm_a - arm_b) error reduction."""
    if len(arm_a_errors) != len(arm_b_errors) or not arm_a_errors:
        raise ValueError("Paired error sequences must be non-empty and equal length.")
    diffs = [float(a) - float(b) for a, b in zip(arm_a_errors, arm_b_errors)]
    nonzero = [d for d in diffs if abs(d) > 1e-12]
    n_nz = len(nonzero)
    sorted_diffs = sorted(diffs)
    mid = len(sorted_diffs) // 2
    median_delta = (
        sorted_diffs[mid]
        if len(sorted_diffs) % 2 == 1
        else 0.5 * (sorted_diffs[mid - 1] + sorted_diffs[mid])
    )
    if n_nz == 0:
        return {
            "n_nonzero": 0,
            "w_plus": 0.0,
            "w_minus": 0.0,
            "median_error_reduction": round(median_delta, 6),
            "p_value": 1.0,
        }

    indexed = sorted(enumerate(nonzero), key=lambda kv: abs(kv[1]))
    ranks = [0.0] * n_nz
    i = 0
    while i < n_nz:
        j = i
        while j + 1 < n_nz and abs(abs(indexed[j + 1][1]) - abs(indexed[i][1])) <= 1e-12:
            j += 1
        avg_rank = 0.5 * ((i + 1) + (j + 1))
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1

    w_plus = sum(r for d, r in zip(nonzero, ranks) if d > 0.0)
    w_minus = sum(r for d, r in zip(nonzero, ranks) if d < 0.0)
    w_stat = min(w_plus, w_minus)
    mean_w = n_nz * (n_nz + 1) / 4.0
    var_w = n_nz * (n_nz + 1) * (2 * n_nz + 1) / 24.0
    if var_w <= 0.0:
        p_val = 1.0
    else:
        z_score = (abs(w_stat - mean_w) - 0.5) / math.sqrt(var_w)
        z_score = max(0.0, z_score)
        p_val = math.erfc(z_score / math.sqrt(2.0))

    return {
        "n_nonzero": n_nz,
        "w_plus": round(w_plus, 4),
        "w_minus": round(w_minus, 4),
        "median_error_reduction": round(median_delta, 6),
        "p_value": round(min(1.0, max(0.0, p_val)), 8),
    }
