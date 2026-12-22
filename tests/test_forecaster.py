"""Unit tests for LightGBMQuantileForecaster and event-grouped CV."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from solhelm.models.forecaster import (
    DEFAULT_QUANTILES,
    LightGBMQuantileForecaster,
    enforce_monotonic_quantiles,
    group_kfold_splits,
)


def _synthetic_data(n_rows: int = 400, n_features: int = 10, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(n_rows, n_features))
    signal = np.exp(0.5 * X[:, 0] - 0.3 * X[:, 1]) + rng.exponential(0.3, size=n_rows)
    y = np.maximum(signal, 0.0)
    return X, y


def test_deterministic_seeded_fit() -> None:
    X, y = _synthetic_data()
    m1 = LightGBMQuantileForecaster(num_boost_round=30, min_data_in_leaf=10, num_leaves=15, seed=123, num_threads=2)
    m2 = LightGBMQuantileForecaster(num_boost_round=30, min_data_in_leaf=10, num_leaves=15, seed=123, num_threads=2)
    m1.fit(X, y)
    m2.fit(X, y)
    p1 = m1.predict(X)
    p2 = m2.predict(X)
    assert np.array_equal(p1.preds, p2.preds)
    assert np.array_equal(p1.raw_preds, p2.raw_preds)


def test_monotonic_quantile_ordering_and_finite_outputs() -> None:
    X, y = _synthetic_data()
    m = LightGBMQuantileForecaster(num_boost_round=30, min_data_in_leaf=10, num_leaves=15, seed=42, num_threads=2)
    m.fit(X, y)
    res = m.predict(X)
    assert res.preds.shape == (len(X), len(DEFAULT_QUANTILES))
    assert np.all(np.isfinite(res.preds))
    assert np.all(res.preds >= 0.0)
    assert np.all(np.diff(res.preds, axis=1) >= 0.0)


def test_crossing_enforcement_and_logging() -> None:
    raw = np.array(
        [
            [0.1, 0.5, 1.2, 1.8],
            [0.6, 0.4, 1.2, 1.8],
            [0.1, 0.5, 1.9, 1.5],
        ],
        dtype=np.float64,
    )
    res = enforce_monotonic_quantiles(raw)
    assert res.n_rows_crossed == 2
    assert res.pair_crossings["q05>q50"] == 1
    assert res.pair_crossings["q50>q90"] == 0
    assert res.pair_crossings["q90>q95"] == 1
    assert np.all(np.diff(res.preds, axis=1) >= 0.0)


def test_group_kfold_zero_event_leakage() -> None:
    rng = np.random.default_rng(99)
    events = np.concatenate([np.full(int(rng.integers(50, 200)), f"DST{i:04d}") for i in range(48)])
    splits = group_kfold_splits(events, n_splits=5)
    assert len(splits) == 5

    seen_val_events: list[str] = []
    for tr_idx, va_idx in splits:
        tr_set = set(events[tr_idx].tolist())
        va_set = set(events[va_idx].tolist())
        assert tr_set.isdisjoint(va_set), "Event ID leaked across train and val!"
        assert len(tr_idx) + len(va_idx) == len(events)
        seen_val_events.extend(va_set)

    assert len(seen_val_events) == 48
    assert set(seen_val_events) == set(events.tolist())
