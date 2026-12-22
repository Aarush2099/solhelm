"""Strict automated causality tests for src/solhelm/models/features.py.

Proves that perturbing ANY L1 input, OTT magnetometer input, or target at any
timestamp strictly after t causes EXACTLY zero (0.0) change in every feature
computed at time t (and at all timestamps <= t).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from solhelm.config import load_config
from solhelm.models.features import build_storm_feature_frame, get_feature_columns


def _make_synthetic_storm(n_minutes: int = 420, lead_in_min: int = 120) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(2026)
    t0 = pd.Timestamp("2000-04-06T00:00:00Z")
    l1_grid = pd.date_range(t0, periods=n_minutes, freq="1min", tz="UTC")
    ott_grid = pd.date_range(t0 - pd.Timedelta(minutes=lead_in_min), periods=n_minutes + lead_in_min, freq="1min", tz="UTC")

    l1 = pd.DataFrame(
        {
            "bx_gsm": rng.normal(0.0, 5.0, size=n_minutes),
            "by_gsm": rng.normal(0.0, 8.0, size=n_minutes),
            "bz_gsm": rng.normal(-3.0, 10.0, size=n_minutes),
            "v_sw": rng.uniform(350.0, 750.0, size=n_minutes),
            "n_p": rng.uniform(2.0, 25.0, size=n_minutes),
        },
        index=l1_grid,
    )
    l1.iloc[15::16, l1.columns.get_loc("v_sw")] = np.nan
    l1.iloc[15::16, l1.columns.get_loc("n_p")] = np.nan

    t_sec = np.arange(len(ott_grid), dtype=np.float64)
    ott = pd.DataFrame(
        {
            "bn_nez_nt": 40.0 * np.sin(t_sec / 20.0) + rng.normal(0.0, 2.0, size=len(ott_grid)),
            "be_nez_nt": 30.0 * np.cos(t_sec / 17.0) + rng.normal(0.0, 2.0, size=len(ott_grid)),
        },
        index=ott_grid,
    )
    return l1, ott


@pytest.mark.parametrize("horizon_min", [30, 60])
@pytest.mark.parametrize("t_idx", [180, 250, 320])
def test_future_perturbation_causes_exact_zero_feature_change(horizon_min: int, t_idx: int) -> None:
    cfg = load_config()
    l1_base, ott_base = _make_synthetic_storm()
    t_cut = l1_base.index[t_idx]

    base = build_storm_feature_frame(l1_base, ott_base, cfg=cfg, horizon_min=horizon_min)
    feat_cols = get_feature_columns(base)

    l1_pert = l1_base.copy()
    future_l1 = l1_pert.index > t_cut
    l1_pert.loc[future_l1, "bx_gsm"] = 999.0
    l1_pert.loc[future_l1, "by_gsm"] = -888.0
    l1_pert.loc[future_l1, "bz_gsm"] = -777.0
    l1_pert.loc[future_l1, "v_sw"] = 2500.0
    l1_pert.loc[future_l1, "n_p"] = 150.0

    ott_pert = ott_base.copy()
    future_ott = ott_pert.index > t_cut
    ott_pert.loc[future_ott, "bn_nez_nt"] = 5000.0
    ott_pert.loc[future_ott, "be_nez_nt"] = -5000.0

    pert = build_storm_feature_frame(l1_pert, ott_pert, cfg=cfg, horizon_min=horizon_min)

    assert pert.loc[t_cut, "y_max_e_vkm"] != base.loc[t_cut, "y_max_e_vkm"]

    past_mask = base.index <= t_cut
    x_base = base.loc[past_mask, feat_cols].to_numpy(dtype=np.float64)
    x_pert = pert.loc[past_mask, feat_cols].to_numpy(dtype=np.float64)

    assert np.array_equal(x_base, x_pert, equal_nan=True), "Future perturbation leaked into causal features!"
    finite = np.isfinite(x_base)
    max_abs_diff = float(np.max(np.abs(x_base[finite] - x_pert[finite])))
    assert max_abs_diff == 0.0


def test_future_sentinel_or_nan_masks_target_without_affecting_past_features() -> None:
    cfg = load_config()
    l1_base, ott_base = _make_synthetic_storm()
    t_idx = 220
    t_cut = l1_base.index[t_idx]

    base = build_storm_feature_frame(l1_base, ott_base, cfg=cfg, horizon_min=30)
    feat_cols = get_feature_columns(base)

    ott_sent = ott_base.copy()
    ott_sent.loc[t_cut + pd.Timedelta(minutes=10), "bn_nez_nt"] = 999999.0
    pert = build_storm_feature_frame(l1_base, ott_sent, cfg=cfg, horizon_min=30)

    assert np.isnan(pert.loc[t_cut, "y_max_e_vkm"])
    assert not bool(pert.loc[t_cut, "is_valid_row"])

    past_mask = base.index <= t_cut
    x_base = base.loc[past_mask, feat_cols].to_numpy(dtype=np.float64)
    x_pert = pert.loc[past_mask, feat_cols].to_numpy(dtype=np.float64)
    assert np.array_equal(x_base, x_pert, equal_nan=True)
