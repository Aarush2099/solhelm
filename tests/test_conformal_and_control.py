"""Unit tests for Split CQR (additive & log-space) and causal dwell alert controller."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from solhelm.control.alert_controller import apply_hysteresis_dwell, evaluate_alert_policy
from solhelm.models.conformal import apply_split_cqr, conformal_upper_quantile, fit_split_cqr


def test_split_cqr_finite_sample_coverage_additive_and_logspace() -> None:
    rng = np.random.default_rng(123)
    n = 1000
    q_hat = rng.uniform(0.1, 2.0, size=n)
    y = np.maximum(q_hat + rng.normal(0.15, 0.4, size=n), 0.0)

    for mode in ("additive", "log_space"):
        for alpha in (0.10, 0.05):
            cal = fit_split_cqr(y, q_hat, alpha=alpha, mode=mode, stride=1)
            u_hat = apply_split_cqr(q_hat, cal)
            cov = float(np.mean(y <= u_hat))
            assert cov >= 1.0 - alpha
            assert np.all(u_hat >= 0.0)


def test_conformal_small_n_returns_inf() -> None:
    assert np.isinf(conformal_upper_quantile(np.array([0.1, 0.2, 0.3, 0.4, 0.5]), alpha=0.10))


def test_dwell_controller_min_dwell_and_strict_causality() -> None:
    trig = np.zeros(40, dtype=bool)
    trig[5] = True  # single 1-min spike
    u = apply_hysteresis_dwell(trig, d_min=15)
    assert not u[:5].any()
    assert u[5:20].all()
    assert not u[20:].any()

    # Future perturbation after t=10 must cause exact 0 change in u[:11]
    trig_pert = trig.copy()
    trig_pert[11:] = True
    u_pert = apply_hysteresis_dwell(trig_pert, d_min=15)
    assert np.array_equal(u[:11], u_pert[:11])


def test_evaluate_alert_policy_do_nothing_vs_always_on() -> None:
    sig = [np.array([0.0, 0.5, 3.0, 0.1, 0.0])]
    y = [np.array([0.2, 0.4, 2.5, 2.6, 0.1])]

    dn = evaluate_alert_policy(sig, y, signal_cutoff=np.inf, tier_threshold_vkm=2.086, d_min=2)
    assert dn.missed_crossing_episodes == 1
    assert dn.missed_crossing_minutes == 2
    assert dn.false_alarm_episodes == 0

    al = evaluate_alert_policy(sig, y, signal_cutoff=-1.0, tier_threshold_vkm=2.086, d_min=2)
    assert al.missed_crossing_episodes == 0
    assert al.missed_crossing_minutes == 0
