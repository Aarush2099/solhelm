"""Unit tests for the §3.1 fill-value and non-positive exclusion rule."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from solhelm.data.solar_wind import resample_l1_causal_1min


def test_mfi_excludes_fill_minus_1e31_and_keeps_minus_1e29() -> None:
    df = pd.DataFrame(
        {
            "timestamp_utc": [
                "1998-02-18T00:13:10Z",
                "1998-02-18T00:13:20Z",
                "1998-02-18T00:13:30Z",
            ],
            "bz_gsm": [-1.0e31, -1.0e29, 0.0],
        }
    )
    out = resample_l1_causal_1min(
        df,
        value_cols=["bz_gsm"],
        grid_start="1998-02-18T00:14:00Z",
        grid_end="1998-02-18T00:14:00Z",
    )
    val = float(out.loc[pd.Timestamp("1998-02-18T00:14:00Z"), "bz_gsm"])
    # -1.0e31 excluded; -1.0e29 and 0.0 both kept -> mean = -0.5e29
    assert np.isfinite(val)
    assert val == (-1.0e29 + 0.0) / 2.0


def test_swe_excludes_fill_minus_1e31_and_zero_values() -> None:
    df = pd.DataFrame(
        {
            "timestamp_utc": [
                "1998-02-18T00:13:10Z",
                "1998-02-18T00:13:20Z",
                "1998-02-18T00:13:30Z",
            ],
            "np_cm3": [-1.0e31, 0.0, 12.5],
            "v_sw_kms": [-1.0e31, 0.0, 420.0],
        }
    )
    out = resample_l1_causal_1min(
        df,
        value_cols=["np_cm3", "v_sw_kms"],
        grid_start="1998-02-18T00:14:00Z",
        grid_end="1998-02-18T00:14:00Z",
        positive_only_cols=("np_cm3", "v_sw_kms"),
    )
    row = out.loc[pd.Timestamp("1998-02-18T00:14:00Z")]
    assert float(row["np_cm3"]) == 12.5
    assert float(row["v_sw_kms"]) == 420.0


def test_swe_bin_all_invalid_is_masked_nan() -> None:
    df = pd.DataFrame(
        {
            "timestamp_utc": [
                "1998-02-18T00:13:10Z",
                "1998-02-18T00:13:20Z",
            ],
            "np_cm3": [-1.0e31, 0.0],
            "v_sw_kms": [-1.0e31, 0.0],
        }
    )
    out = resample_l1_causal_1min(
        df,
        value_cols=["np_cm3", "v_sw_kms"],
        grid_start="1998-02-18T00:14:00Z",
        grid_end="1998-02-18T00:14:00Z",
        positive_only_cols=("np_cm3", "v_sw_kms"),
    )
    row = out.loc[pd.Timestamp("1998-02-18T00:14:00Z")]
    assert np.isnan(float(row["np_cm3"]))
    assert np.isnan(float(row["v_sw_kms"]))


def test_mfi_keeps_minus_100_in_bz_and_bx() -> None:
    df = pd.DataFrame(
        {
            "timestamp_utc": [
                "1998-02-18T00:13:10Z",
                "1998-02-18T00:13:20Z",
            ],
            "bx_gsm": [-100.0, -1.0e31],
            "bz_gsm": [-100.0, -1.0e31],
        }
    )
    out = resample_l1_causal_1min(
        df,
        value_cols=["bx_gsm", "bz_gsm"],
        grid_start="1998-02-18T00:14:00Z",
        grid_end="1998-02-18T00:14:00Z",
    )
    row = out.loc[pd.Timestamp("1998-02-18T00:14:00Z")]
    assert int(out["bx_gsm"].notna().sum()) == 1
    assert int(out["bz_gsm"].notna().sum()) == 1
    assert float(row["bx_gsm"]) == -100.0
    assert float(row["bz_gsm"]) == -100.0
