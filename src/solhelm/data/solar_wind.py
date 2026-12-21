"""Unshifted L1 solar wind helpers and gating rules (STORM_PROTOCOL §3)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _parse_utc(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)
    normalized = value.replace("Z", "+00:00")
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def is_wind_fallback_allowed(
    date_utc: str | datetime,
    x_gse_re: float | None,
    cfg: dict[str, Any],
) -> bool:
    """Return True iff Wind satisfies both §3 fallback gate conditions.

    Conditions (read from ``cfg["l1_gating"]``):
    - ``date_utc >= wind_min_date_utc`` (``2004-07-01T00:00:00Z``)
    - ``x_gse_re is not None`` and ``x_gse_re >= wind_min_x_gse_re`` (``150.0 R_E``)
    """
    if x_gse_re is None:
        return False
    gate = cfg["l1_gating"]
    min_date = _parse_utc(str(gate["wind_min_date_utc"]))
    min_x_re = float(gate["wind_min_x_gse_re"])
    return (_parse_utc(date_utc) >= min_date) and (float(x_gse_re) >= min_x_re)


def resample_l1_causal_1min(
    df: pd.DataFrame,
    value_cols: list[str],
    grid_start: str | pd.Timestamp,
    grid_end: str | pd.Timestamp,
    fill_threshold: float = -1.0e30,
    positive_only_cols: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Resample raw L1 samples onto right-closed 1-minute UTC bins ``(t - 60 s, t]``.

    Each bin is labeled by its right edge ``t``. Empty bins remain ``NaN`` (never
    interpolated). No centered windows are used.
    """
    work = df.copy()
    work["ts"] = pd.to_datetime(work["timestamp_utc"], utc=True)
    for col in value_cols:
        work.loc[work[col] <= fill_threshold, col] = np.nan
        if col in positive_only_cols:
            work.loc[work[col] <= 0.0, col] = np.nan

    start_ts = pd.Timestamp(grid_start)
    end_ts = pd.Timestamp(grid_end)
    if start_ts.tzinfo is None:
        start_ts = start_ts.tz_localize("UTC")
    else:
        start_ts = start_ts.tz_convert("UTC")
    if end_ts.tzinfo is None:
        end_ts = end_ts.tz_localize("UTC")
    else:
        end_ts = end_ts.tz_convert("UTC")

    grid = pd.date_range(start_ts, end_ts, freq="1min", tz="UTC")
    return (
        work.set_index("ts")[value_cols]
        .resample("1min", closed="right", label="right")
        .mean()
        .reindex(grid)
    )


def load_and_resample_ace_files(
    mfi_csv: str | Path,
    swe_csv: str | Path,
    grid_start: str | pd.Timestamp,
    grid_end: str | pd.Timestamp,
) -> pd.DataFrame:
    """Load raw CDAWeb HAPI ACE MFI/SWE CSVs and resample causally onto 1-min UTC grid."""
    mfi = pd.read_csv(mfi_csv, header=None, names=["timestamp_utc", "bx_gsm", "by_gsm", "bz_gsm"])
    swe = pd.read_csv(swe_csv, header=None, names=["timestamp_utc", "np_cm3", "v_sw_kms"])

    mfi_1m = resample_l1_causal_1min(mfi, ["bx_gsm", "by_gsm", "bz_gsm"], grid_start, grid_end)
    swe_1m = resample_l1_causal_1min(
        swe,
        ["np_cm3", "v_sw_kms"],
        grid_start,
        grid_end,
        positive_only_cols=("np_cm3", "v_sw_kms"),
    )
    out = pd.concat([mfi_1m, swe_1m], axis=1)
    out["p_dyn_npa"] = 1.6726e-6 * out["np_cm3"] * (out["v_sw_kms"] ** 2)
    return out
