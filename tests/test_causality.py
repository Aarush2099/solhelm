"""Causality tests for the surface impedance FIR filter and linear convolution."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from solhelm.config import load_config
from solhelm.sim.impedance import b_to_e_causal, impulse_response


def test_impulse_response_zero_for_negative_lags() -> None:
    cfg = load_config()
    lags, response = impulse_response(cfg)
    negative_mask = lags < 0.0
    assert np.any(negative_mask)
    assert np.all(response[negative_mask] == 0.0)
    assert np.all(response[~negative_mask] > 0.0)


def test_b_to_e_does_not_leak_future_inputs() -> None:
    cfg = load_config()
    n = 120
    t_split = 60
    rng = np.random.default_rng(7)
    b_n_1 = rng.normal(0.0, 50.0, size=n)
    b_e_1 = rng.normal(0.0, 50.0, size=n)

    b_n_2 = b_n_1.copy()
    b_e_2 = b_e_1.copy()
    b_n_2[t_split + 1 :] += 1000.0
    b_e_2[t_split + 1 :] -= 1000.0

    e_n_1, e_e_1 = b_to_e_causal(b_n_1, b_e_1, cfg)
    e_n_2, e_e_2 = b_to_e_causal(b_n_2, b_e_2, cfg)

    np.testing.assert_array_equal(e_n_1[: t_split + 1], e_n_2[: t_split + 1])
    np.testing.assert_array_equal(e_e_1[: t_split + 1], e_e_2[: t_split + 1])
