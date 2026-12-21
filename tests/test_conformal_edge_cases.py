"""Verify finite-sample one-sided split conformal quantile edge cases in code."""

from __future__ import annotations

import math

import numpy as np


def split_conformal_upper_quantile(scores: np.ndarray, alpha: float) -> tuple[int, float]:
    """Return ``(rank_index_1based, delta)`` for one-sided split conformal.

    Computes ``k = ceil((n + 1) * (1 - alpha))``.
    Returns ``+inf`` when ``k > n``; otherwise returns the k-th order statistic.
    """
    arr = np.sort(np.asarray(scores, dtype=np.float64))
    n = arr.size
    if n == 0:
        return 1, float("inf")
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return k, float("inf")
    return k, float(arr[k - 1])


def test_n10_alpha_01_is_finite() -> None:
    scores = np.arange(1, 11, dtype=np.float64)
    k, delta = split_conformal_upper_quantile(scores, alpha=0.1)
    print(f"n=10, alpha=0.1 -> raw={(10 + 1) * (1.0 - 0.1)!r}, ceil={k}, delta={delta}")
    assert k == 10
    assert math.isfinite(delta)
    assert delta == 10.0


def test_n9_alpha_01_is_finite() -> None:
    scores = np.arange(1, 10, dtype=np.float64)
    k, delta = split_conformal_upper_quantile(scores, alpha=0.1)
    print(f"n=9, alpha=0.1 -> raw={(9 + 1) * (1.0 - 0.1)!r}, ceil={k}, delta={delta}")
    assert k == 9
    assert math.isfinite(delta)
    assert delta == 9.0


def test_n5_alpha_01_returns_pos_inf() -> None:
    scores = np.arange(1, 6, dtype=np.float64)
    k, delta = split_conformal_upper_quantile(scores, alpha=0.1)
    print(f"n=5, alpha=0.1 -> raw={(5 + 1) * (1.0 - 0.1)!r}, ceil={k}, delta={delta}")
    assert k == 6
    assert k > len(scores)
    assert math.isinf(delta) and delta > 0.0
