"""Unit tests for the Wind L1 fallback gate (docs/STORM_PROTOCOL.md §3)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from solhelm.config import load_config
from solhelm.data.solar_wind import is_wind_fallback_allowed


def test_wind_rejected_before_min_date() -> None:
    cfg = load_config()
    assert not is_wind_fallback_allowed("2004-06-30T23:59:59Z", x_gse_re=200.0, cfg=cfg)


def test_wind_rejected_below_min_x_gse() -> None:
    cfg = load_config()
    assert not is_wind_fallback_allowed("2004-07-01T00:00:00Z", x_gse_re=149.99, cfg=cfg)


def test_wind_rejected_when_position_missing() -> None:
    cfg = load_config()
    assert not is_wind_fallback_allowed("2010-05-01T00:00:00Z", x_gse_re=None, cfg=cfg)


def test_wind_accepted_when_both_conditions_hold() -> None:
    cfg = load_config()
    assert is_wind_fallback_allowed("2004-07-01T00:00:00Z", x_gse_re=150.0, cfg=cfg)
    assert is_wind_fallback_allowed("2015-03-17T00:00:00Z", x_gse_re=210.5, cfg=cfg)
