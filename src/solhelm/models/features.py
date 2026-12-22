"""Strictly causal ML feature and target pipeline for Solhelm (STORM_PROTOCOL.md §4 / v1.1).

Causal invariant:
    - Every feature at alert time t depends ONLY on timestamps s <= t.
    - Target y_max_e_vkm (and diagnostic y_max_dbdt_nt_min) depends strictly
      on future timestamps tau in (t, t + H].
    - Missing L1 or SuperMAG OTT observations (including masked 999999 sentinels
      and 64-tap FIR NaN propagation) are NEVER interpolated. Any target window
      containing a NaN is masked out; any row missing required causal lookback
      inputs is masked out.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from solhelm.config import load_config
from solhelm.data.supermag import mask_supermag_sentinels
from solhelm.sim.impedance import b_to_e_causal

# Ottawa (OTT) geographic longitude (degrees East) for local solar/magnetic time proxy.
OTT_LON_DEG = -75.55
P_DYN_COEFF = 1.6726e-6
DEFAULT_LOOKBACK_WINDOWS: tuple[int, ...] = (5, 15, 30, 60, 180)
ROLLING_SIGNALS: tuple[str, ...] = (
    "bz_gsm",
    "v_sw",
    "p_dyn",
    "newell_coupling",
    "ey_rect",
    "e_mag_t",
    "dbdt_t",
)


@dataclass(frozen=True)
class DatasetSummary:
    """Summary statistics for the built supervised training matrix."""

    horizon_min: int
    n_storms: int
    n_total_rows: int
    n_valid_rows: int
    n_masked_rows: int
    pct_masked: float
    n_features: int
    feature_columns: tuple[str, ...]
    target_stats: dict[str, float]


def compute_newell_coupling(
    by_gsm: np.ndarray,
    bz_gsm: np.ndarray,
    v_sw: np.ndarray,
) -> np.ndarray:
    """Compute Newell magnetopause coupling dPhi_MP/dt = v^(4/3) * B_T^(2/3) * sin^(8/3)(theta_c / 2)."""
    by = np.asarray(by_gsm, dtype=np.float64)
    bz = np.asarray(bz_gsm, dtype=np.float64)
    v = np.asarray(v_sw, dtype=np.float64)
    bt = np.hypot(by, bz)
    theta_c = np.arctan2(np.abs(by), bz)  # in [0, pi]
    sin_half = np.sin(0.5 * theta_c)
    with np.errstate(invalid="ignore"):
        out = np.power(np.maximum(v, 0.0), 4.0 / 3.0) * np.power(bt, 2.0 / 3.0) * np.power(sin_half, 8.0 / 3.0)
    bad = ~np.isfinite(by) | ~np.isfinite(bz) | ~np.isfinite(v) | (v < 0.0)
    out = np.where(bad, np.nan, out)
    return out


def compute_half_wave_rectifier(bz_gsm: np.ndarray, v_sw: np.ndarray) -> np.ndarray:
    """Compute half-wave rectifier electric field Ey = -v_sw * min(Bz, 0)."""
    bz = np.asarray(bz_gsm, dtype=np.float64)
    v = np.asarray(v_sw, dtype=np.float64)
    out = -v * np.minimum(bz, 0.0)
    bad = ~np.isfinite(bz) | ~np.isfinite(v)
    return np.where(bad, np.nan, out)


def compute_dbdt_horizontal(bn_nt: np.ndarray, be_nt: np.ndarray, dt_min: float = 1.0) -> np.ndarray:
    """Compute strictly causal backward-difference ||dB_H/dt||_t [nT/min] using (t-1, t]."""
    bn = np.asarray(bn_nt, dtype=np.float64)
    be = np.asarray(be_nt, dtype=np.float64)
    out = np.full(bn.shape, np.nan, dtype=np.float64)
    if len(bn) < 2:
        return out
    dbn = (bn[1:] - bn[:-1]) / dt_min
    dbe = (be[1:] - be[:-1]) / dt_min
    out[1:] = np.hypot(dbn, dbe)
    return out


def compute_future_window_max(values: np.ndarray, horizon_min: int) -> np.ndarray:
    """Compute max_{tau in (t, t + H]} values[tau], returning NaN if ANY element in (t, t + H] is NaN."""
    if horizon_min < 1:
        raise ValueError(f"horizon_min must be >= 1, got {horizon_min}")
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= horizon_min:
        return out
    windows = np.lib.stride_tricks.sliding_window_view(arr[1:], window_shape=horizon_min)
    out[: n - horizon_min] = np.max(windows, axis=1)
    return out


def _causal_rolling_features(
    series: pd.Series,
    prefix: str,
    windows: Sequence[int],
) -> dict[str, np.ndarray]:
    """Compute strictly causal rolling mean, std, max, and ramp over each window w ending at t.

    A rolling statistic at time t uses ONLY indices [t - w + 1, ..., t]:
      - mean, max require at least ceil(0.5 * w) valid samples (handles 64s SWE cadence
        on 1-min grids without interpolation while masking true data gaps).
      - std requires at least max(2, ceil(0.5 * w)) valid samples.
      - ramp is defined as x(t) - rolling_mean_w(t) (strictly causal, zero future leakage).
      - The first w - 1 rows of the series are forced to NaN so every valid row has a full
        w-minute lookback history.
    """
    feats: dict[str, np.ndarray] = {}
    vals = series.to_numpy(dtype=np.float64)
    for w in windows:
        min_p = max(1, int(np.ceil(0.5 * w)))
        min_p_std = max(2, min_p)
        roll = series.rolling(window=w, min_periods=min_p)
        mean_arr = roll.mean().to_numpy(dtype=np.float64, copy=True)
        max_arr = roll.max().to_numpy(dtype=np.float64, copy=True)
        std_arr = series.rolling(window=w, min_periods=min_p_std).std(ddof=1).to_numpy(dtype=np.float64, copy=True)
        ramp_arr = vals - mean_arr
        if w > 1:
            mean_arr[: w - 1] = np.nan
            max_arr[: w - 1] = np.nan
            std_arr[: w - 1] = np.nan
            ramp_arr[: w - 1] = np.nan
        feats[f"{prefix}_mean_{w}m"] = mean_arr
        feats[f"{prefix}_std_{w}m"] = std_arr
        feats[f"{prefix}_max_{w}m"] = max_arr
        feats[f"{prefix}_ramp_{w}m"] = ramp_arr
    return feats


def build_storm_feature_frame(
    l1_df: pd.DataFrame,
    ott_df: pd.DataFrame,
    cfg: dict[str, Any] | None = None,
    horizon_min: int = 30,
    lookback_windows: Sequence[int] = DEFAULT_LOOKBACK_WINDOWS,
    window_start_utc: pd.Timestamp | None = None,
    window_end_utc: pd.Timestamp | None = None,
    event_id: str | None = None,
) -> pd.DataFrame:
    """Build strictly causal features and forward-horizon targets for a single storm."""
    if cfg is None:
        cfg = load_config()
    if horizon_min < 1:
        raise ValueError(f"horizon_min must be >= 1, got {horizon_min}")

    l1 = l1_df.copy()
    if not isinstance(l1.index, pd.DatetimeIndex):
        l1.index = pd.to_datetime(l1.index, utc=True)
    elif l1.index.tz is None:
        l1.index = l1.index.tz_localize("UTC")
    l1 = l1.sort_index()

    rename_map = {"v_sw_kms": "v_sw", "np_cm3": "n_p", "p_dyn_npa": "p_dyn"}
    l1 = l1.rename(columns={k: v for k, v in rename_map.items() if k in l1.columns and v not in l1.columns})
    for col in ("bx_gsm", "by_gsm", "bz_gsm", "v_sw", "n_p"):
        if col not in l1.columns:
            raise ValueError(f"l1_df missing required column: {col}")
    if "p_dyn" not in l1.columns:
        l1["p_dyn"] = P_DYN_COEFF * l1["n_p"].to_numpy(dtype=float) * (l1["v_sw"].to_numpy(dtype=float) ** 2)

    ott = ott_df.copy()
    if not isinstance(ott.index, pd.DatetimeIndex):
        ott.index = pd.to_datetime(ott.index, utc=True)
    elif ott.index.tz is None:
        ott.index = ott.index.tz_localize("UTC")
    ott = ott[~ott.index.duplicated(keep="first")].sort_index()

    t_start_eval = pd.Timestamp(window_start_utc).ceil("1min") if window_start_utc is not None else l1.index.min()
    t_end_eval = pd.Timestamp(window_end_utc).floor("1min") if window_end_utc is not None else l1.index.max()
    if t_start_eval.tzinfo is None:
        t_start_eval = t_start_eval.tz_localize("UTC")
    if t_end_eval.tzinfo is None:
        t_end_eval = t_end_eval.tz_localize("UTC")
    eval_grid = pd.date_range(t_start_eval, t_end_eval, freq="1min", tz="UTC")

    ott_t0 = min(ott.index.min(), eval_grid[0]) if len(ott) > 0 else eval_grid[0]
    ott_t1 = max(ott.index.max(), eval_grid[-1]) if len(ott) > 0 else eval_grid[-1]
    e_grid = pd.date_range(ott_t0, ott_t1, freq="1min", tz="UTC")

    p_ott = ott.reindex(e_grid)
    bn_masked, be_masked = mask_supermag_sentinels(
        p_ott["bn_nez_nt"].to_numpy(dtype=float),
        p_ott["be_nez_nt"].to_numpy(dtype=float),
    )
    e_n, e_e = b_to_e_causal(bn_masked, be_masked, cfg)
    e_mag_full = np.hypot(e_n, e_e)
    dbdt_full = compute_dbdt_horizontal(bn_masked, be_masked, dt_min=1.0)

    e_mag_eval = pd.Series(e_mag_full, index=e_grid).reindex(eval_grid).to_numpy(dtype=np.float64)
    dbdt_eval = pd.Series(dbdt_full, index=e_grid).reindex(eval_grid).to_numpy(dtype=np.float64)

    y_max_e = compute_future_window_max(e_mag_eval, horizon_min=horizon_min)
    y_max_dbdt = compute_future_window_max(dbdt_eval, horizon_min=horizon_min)

    l1_eval = l1.reindex(eval_grid)
    bx = l1_eval["bx_gsm"].to_numpy(dtype=np.float64)
    by = l1_eval["by_gsm"].to_numpy(dtype=np.float64)
    bz = l1_eval["bz_gsm"].to_numpy(dtype=np.float64)
    v_sw = l1_eval["v_sw"].to_numpy(dtype=np.float64)
    n_p = l1_eval["n_p"].to_numpy(dtype=np.float64)
    p_dyn = l1_eval["p_dyn"].to_numpy(dtype=np.float64)

    newell = compute_newell_coupling(by, bz, v_sw)
    ey_rect = compute_half_wave_rectifier(bz, v_sw)

    ut_hours = eval_grid.hour.to_numpy(dtype=np.float64) + eval_grid.minute.to_numpy(dtype=np.float64) / 60.0
    mlt_hours = (ut_hours + OTT_LON_DEG / 15.0) % 24.0
    mlt_angle = 2.0 * np.pi * mlt_hours / 24.0
    doy = eval_grid.dayofyear.to_numpy(dtype=np.float64) + ut_hours / 24.0
    doy_angle = 2.0 * np.pi * doy / 365.25

    data: dict[str, Any] = {
        "bx_gsm": bx,
        "by_gsm": by,
        "bz_gsm": bz,
        "v_sw": v_sw,
        "n_p": n_p,
        "p_dyn": p_dyn,
        "newell_coupling": newell,
        "ey_rect": ey_rect,
        "e_mag_t": e_mag_eval,
        "dbdt_t": dbdt_eval,
        "mlt_sin": np.sin(mlt_angle),
        "mlt_cos": np.cos(mlt_angle),
        "doy_sin": np.sin(doy_angle),
        "doy_cos": np.cos(doy_angle),
    }

    for sig in ROLLING_SIGNALS:
        s = pd.Series(data[sig], index=eval_grid)
        data.update(_causal_rolling_features(s, prefix=sig, windows=lookback_windows))

    feature_cols = list(data.keys())
    frame = pd.DataFrame(data, index=eval_grid)
    frame.index.name = "timestamp_utc"
    frame["y_max_e_vkm"] = y_max_e
    frame["y_max_dbdt_nt_min"] = y_max_dbdt

    feat_ok = np.all(np.isfinite(frame[feature_cols].to_numpy(dtype=np.float64)), axis=1)
    tgt_ok = np.isfinite(y_max_e) & np.isfinite(y_max_dbdt)
    frame["is_valid_row"] = feat_ok & tgt_ok

    if event_id is not None:
        frame.insert(0, "event_id", event_id)
    frame.attrs["feature_columns"] = feature_cols
    frame.attrs["horizon_min"] = horizon_min
    return frame


def get_feature_columns(frame: pd.DataFrame) -> list[str]:
    """Return the ordered list of causal feature column names from a built frame."""
    if "feature_columns" in frame.attrs:
        return list(frame.attrs["feature_columns"])
    exclude = {"event_id", "y_max_e_vkm", "y_max_dbdt_nt_min", "is_valid_row"}
    return [c for c in frame.columns if c not in exclude]


def build_training_dataset(
    repo_root: Path | None = None,
    cfg: dict[str, Any] | None = None,
    horizon_min: int = 30,
    lookback_windows: Sequence[int] = DEFAULT_LOOKBACK_WINDOWS,
) -> tuple[pd.DataFrame, DatasetSummary]:
    """Build the full supervised causal training dataset across the 48 PASS Training storms (1998-2002)."""
    root = repo_root or Path(__file__).resolve().parents[3]
    if cfg is None:
        cfg = load_config()

    summary_rows = json.loads((root / "data" / "raw" / "batch_54_summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((root / "data" / "raw" / "MANIFEST.json").read_text(encoding="utf-8"))
    ott_map = {e["event_id"]: root / e["file_path"] for e in manifest["raw_files"] if e.get("station") == "OTT"}
    cat = pd.read_csv(root / "data" / "catalog" / "events_dst_le_m100.csv").set_index("event_id")

    train_cutoff = pd.Timestamp(cfg["splits"]["train"]["onset_before"])
    passing = [r for r in summary_rows if r["pass"]]

    frames: list[pd.DataFrame] = []
    for r in passing:
        ev = r["event_id"]
        onset = pd.Timestamp(r["onset_utc"])
        if onset >= train_cutoff:
            raise RuntimeError(f"Non-training storm {ev} ({onset}) encountered in build_training_dataset")

        l1_path = root / "data" / "raw" / "ace_1min" / f"{ev}_ace_1min.csv"
        l1_df = pd.read_csv(l1_path, index_col="timestamp_utc", parse_dates=True)

        recs = json.loads(ott_map[ev].read_text(encoding="utf-8"))
        ott_df = pd.DataFrame(
            {
                "timestamp_utc": pd.to_datetime([x["tval"] for x in recs], unit="s", utc=True),
                "bn_nez_nt": [x["N"]["nez"] for x in recs],
                "be_nez_nt": [x["E"]["nez"] for x in recs],
            }
        ).set_index("timestamp_utc")

        ws = pd.Timestamp(cat.loc[ev, "window_start_utc"])
        we = pd.Timestamp(cat.loc[ev, "window_end_utc"])
        df_ev = build_storm_feature_frame(
            l1_df=l1_df,
            ott_df=ott_df,
            cfg=cfg,
            horizon_min=horizon_min,
            lookback_windows=lookback_windows,
            window_start_utc=ws,
            window_end_utc=we,
            event_id=ev,
        )
        frames.append(df_ev)

    full_df = pd.concat(frames, axis=0)
    feat_cols = get_feature_columns(frames[0])
    full_df.attrs["feature_columns"] = feat_cols
    full_df.attrs["horizon_min"] = horizon_min

    valid_df = full_df[full_df["is_valid_row"]].copy()
    y = valid_df["y_max_e_vkm"].to_numpy(dtype=np.float64)
    n_total = len(full_df)
    n_valid = len(valid_df)
    n_masked = n_total - n_valid
    pct_masked = 100.0 * n_masked / n_total if n_total else 0.0

    target_stats = {
        "min": float(np.min(y)),
        "p50": float(np.percentile(y, 50)),
        "p90": float(np.percentile(y, 90)),
        "p99": float(np.percentile(y, 99)),
        "max": float(np.max(y)),
    }
    summary = DatasetSummary(
        horizon_min=horizon_min,
        n_storms=len(passing),
        n_total_rows=n_total,
        n_valid_rows=n_valid,
        n_masked_rows=n_masked,
        pct_masked=pct_masked,
        n_features=len(feat_cols),
        feature_columns=tuple(feat_cols),
        target_stats=target_stats,
    )
    return full_df, summary
