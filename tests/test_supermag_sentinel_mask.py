"""Unit tests: SuperMAG 999999 missing-data sentinels are masked before impedance.py runs."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from solhelm.config import load_config
from solhelm.data.supermag import SUPERMAG_SENTINEL_ABS, mask_supermag_sentinels
from solhelm.sim.impedance import b_to_e_causal


def _series(n: int = 240) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(n, dtype=np.float64)
    return 20.0 * np.sin(t / 15.0), 10.0 * np.cos(t / 11.0)


def test_sentinel_threshold_is_99999() -> None:
    assert SUPERMAG_SENTINEL_ABS == 99999.0


def test_sentinels_masked_in_both_components() -> None:
    bn, be = _series()
    bn[50] = 999999.0
    be[80] = -999999.0
    bn[100] = 99999.0
    mn, me = mask_supermag_sentinels(bn, be)
    for i in (50, 80, 100):
        assert np.isnan(mn[i]) and np.isnan(me[i])
    keep = np.ones(len(bn), dtype=bool)
    keep[[50, 80, 100]] = False
    assert np.array_equal(mn[keep], bn[keep]) and np.array_equal(me[keep], be[keep])
    # inputs are not modified in place
    assert bn[50] == 999999.0


def test_real_values_below_threshold_are_kept() -> None:
    bn = np.array([-2500.0, 0.0, 3000.0, -99998.9])
    be = np.array([1500.0, -3000.0, 10.0, 5.0])
    mn, me = mask_supermag_sentinels(bn, be)
    assert np.array_equal(mn, bn) and np.array_equal(me, be)


def test_unmasked_sentinel_corrupts_e_but_masked_input_gives_nan_only_locally() -> None:
    cfg = load_config()
    taps = int(cfg["impedance"]["fir_num_taps"])
    bn, be = _series()
    bn[100] = 999999.0
    en_bad, ee_bad = b_to_e_causal(bn, be, cfg)
    assert np.nanmax(np.hypot(en_bad, ee_bad)) > 1000.0  # sentinel leaks into |E|
    mn, me = mask_supermag_sentinels(bn, be)
    en, ee = b_to_e_causal(mn, me, cfg)
    emag = np.hypot(en, ee)
    assert np.nanmax(emag) < 10.0
    nan_idx = np.where(np.isnan(emag))[0]
    # NaN spans the sentinel minute and the FIR memory after it, nothing before
    assert nan_idx.min() == 100
    assert nan_idx.max() <= 100 + taps
    assert not np.isnan(emag[:100]).any()
