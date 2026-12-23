"""Unit tests for Phase 3C Mondrian Log-Space CQR and Online ACI (STORM_PROTOCOL v1.1.3)."""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from solhelm.conformal import (
    assign_regimes,
    apply_mondrian_log_cqr,
    fit_mondrian_log_cqr,
    run_mondrian_aci_storm,
)


def _synthetic_cal(n_per_regime: int = 400, alpha: float = 0.05):
    rng = np.random.default_rng(7)
    q95 = np.concatenate([
        rng.uniform(0.05, 0.45, size=n_per_regime),
        rng.uniform(0.55, 1.45, size=n_per_regime),
        rng.uniform(1.55, 4.50, size=n_per_regime),
    ])
    # Heteroscedastic errors across regimes so Mondrian actually separates scales
    y = np.concatenate([
        np.maximum(q95[:n_per_regime] + rng.normal(0.0, 0.05, size=n_per_regime), 0.0),
        np.maximum(q95[n_per_regime:2 * n_per_regime] + rng.normal(0.2, 0.35, size=n_per_regime), 0.0),
        np.maximum(q95[2 * n_per_regime:] * rng.uniform(0.8, 1.8, size=n_per_regime), 0.0),
    ])
    cal = fit_mondrian_log_cqr(y, q95, q95, alpha=alpha, stride=1, cutoffs=(0.5, 1.5))
    return y, q95, cal


def test_regime_assignment_uses_only_q95_never_y() -> None:
    sig = inspect.signature(assign_regimes)
    assert list(sig.parameters.keys()) == ["q95_hat", "cutoffs"]

    q95 = np.array([0.0, 0.4999, 0.5, 1.4999, 1.5, 10.0])
    reg = assign_regimes(q95, cutoffs=(0.5, 1.5))
    assert reg.tolist() == [0, 0, 1, 1, 2, 2]

    # Verify Mondrian inference ignores Y completely (takes only q_hat, q95_hat, cal)
    apply_sig = inspect.signature(apply_mondrian_log_cqr)
    assert list(apply_sig.parameters.keys()) == ["q_hat", "q95_hat", "cal"]

    _, _, cal = _synthetic_cal()
    u = apply_mondrian_log_cqr(q95, q95, cal)
    assert u.shape == q95.shape
    assert np.all(u >= 0.0)


def test_aci_strict_h_step_feedback_delay_contiguous_and_gapped() -> None:
    _, _, cal = _synthetic_cal(n_per_regime=500, alpha=0.05)
    rng = np.random.default_rng(19)
    n = 120
    H = 30
    t_check = 75
    q95 = rng.uniform(0.2, 3.0, size=n)
    y_base = np.maximum(q95 * 0.9, 0.0)

    # Contiguous index mode: perturb every target inside (t_check - H, n)
    y_pert = y_base.copy()
    y_pert[t_check - H + 1:] = 1e6

    res_base = run_mondrian_aci_storm(y_base, q95, q95, cal, horizon_min=H, gamma=0.02)
    res_pert = run_mondrian_aci_storm(y_pert, q95, q95, cal, horizon_min=H, gamma=0.02)

    assert np.array_equal(res_base.alpha_trace[:t_check + 1], res_pert.alpha_trace[:t_check + 1])
    assert np.array_equal(res_base.u_hat[:t_check + 1], res_pert.u_hat[:t_check + 1])

    # Exact H-step activation: perturbing y[t_check - H] MUST change alpha_trace[t_check + 1]
    y_edge = y_base.copy()
    y_edge[t_check - H] = 1e6
    res_edge = run_mondrian_aci_storm(y_edge, q95, q95, cal, horizon_min=H, gamma=0.02)
    assert np.array_equal(res_base.alpha_trace[:t_check + 1], res_edge.alpha_trace[:t_check + 1])
    assert res_edge.alpha_trace[t_check + 1] < res_base.alpha_trace[t_check + 1]

    # Timestamp-aware mode with a missing-minute gap
    ts = pd.date_range("2010-01-01T00:00:00Z", periods=n, freq="1min", tz="UTC").to_numpy()
    keep = np.ones(n, dtype=bool)
    keep[50:60] = False  # 10-minute gap
    ts_g = ts[keep]
    y_g = y_base[keep]
    q_g = q95[keep]
    idx_check = 60  # check target sealing inside (ts_g[idx_check] - H min, ts_g[idx_check]]
    sealed_mask = (pd.DatetimeIndex(ts_g) > pd.Timestamp(ts_g[idx_check]) - pd.Timedelta(minutes=H))
    y_g_pert = y_g.copy()
    y_g_pert[sealed_mask] = 1e6

    rg_base = run_mondrian_aci_storm(y_g, q_g, q_g, cal, horizon_min=H, gamma=0.02, timestamps=ts_g)
    rg_pert = run_mondrian_aci_storm(y_g_pert, q_g, q_g, cal, horizon_min=H, gamma=0.02, timestamps=ts_g)
    assert np.array_equal(rg_base.alpha_trace[:idx_check + 1], rg_pert.alpha_trace[:idx_check + 1])
    assert np.array_equal(rg_base.u_hat[:idx_check + 1], rg_pert.u_hat[:idx_check + 1])


def test_aci_alpha_always_clipped_to_bounds() -> None:
    _, _, cal = _synthetic_cal(n_per_regime=300, alpha=0.05)
    n = 600  # enough updates for gamma=0.01 (+0.0005/step) to hit 0.30 upper clip
    q95 = np.full(n, 2.0)

    for gamma in (0.01, 0.02, 0.05):
        # All misses -> alpha drives down to 0.005
        res_hi = run_mondrian_aci_storm(np.full(n, 1e6), q95, q95, cal, horizon_min=30, gamma=gamma)
        assert np.all((res_hi.alpha_trace >= 0.005) & (res_hi.alpha_trace <= 0.30))
        assert np.isclose(res_hi.alpha_trace[-1], 0.005)

        # All hits -> alpha drives up to 0.30
        res_lo = run_mondrian_aci_storm(np.zeros(n), q95, q95, cal, horizon_min=30, gamma=gamma)
        assert np.all((res_lo.alpha_trace >= 0.005) & (res_lo.alpha_trace <= 0.30))
        assert np.isclose(res_lo.alpha_trace[-1], 0.30)


def test_mondrian_per_regime_coverage_and_small_nr_inf() -> None:
    y, q95, cal = _synthetic_cal(n_per_regime=400, alpha=0.05)
    u = apply_mondrian_log_cqr(q95, q95, cal)
    reg = assign_regimes(q95, cutoffs=cal.cutoffs)
    for r in (0, 1, 2):
        mk = reg == r
        assert float(np.mean(y[mk] <= u[mk])) >= 0.95

    # Only 5 points in R2 with alpha=0.05 -> ceil(6*0.95)=6 > 5 -> +inf
    q_small = np.array([0.1] * 30 + [1.0] * 30 + [2.0] * 5)
    y_small = q_small + 0.1
    cal_small = fit_mondrian_log_cqr(y_small, q_small, q_small, alpha=0.05, stride=1, cutoffs=(0.5, 1.5))
    assert np.isinf(cal_small.deltas_log[2])
    assert np.isfinite(cal_small.deltas_log[0])
    assert np.isfinite(cal_small.deltas_log[1])
