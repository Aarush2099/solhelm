"""NOAA NCEI operational DSCOVR (f1m/m1m) reader, causal aligner, and holdout-existence checker.

Follows docs/PREREG_v1.2.0.md verbatim:
  - Archive base URL: https://archive.data.noaa.gov/satellite-spaceweather
  - Timestamp convention verified on Calibration DST0416 (2016-10-13): NCEI timestamps are
    left-edge bin-start [t, t+60s). Applying a strict +1 min shift aligns them onto
    Solhelm's right-edge (t-60s, t] causality invariant.
  - Strict no-interpolation: missing minutes remain NaN.
  - Provisional Holdout (DST0445-DST0447): ONLY HTTP directory listing / HEAD checks allowed.
"""

from __future__ import annotations

import gzip
import hashlib
import re
import urllib.request
import warnings
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import netCDF4 as nc
import numpy as np
import pandas as pd

NCEI_BASE_URL = "https://archive.data.noaa.gov/satellite-spaceweather"
FC_1M_PREFIX = "DSCOVR/DSCOVR/FC/f1m/"
MAG_1M_PREFIX = "DSCOVR/DSCOVR/MAG/m1m/"
SOLAR1_SWIPS_PREFIX = "SWFO/SOLAR-1/SWIPS/"
SOLAR1_MAG_PREFIX = "SWFO/SOLAR-1/MAG/"
S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
P_DYN_CONST = 1.6726e-6
NCEI_FILL_THRESHOLD = -99990.0
USER_AGENT = "Solhelm-research/1.2"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def s3_list_keys(prefix: str, delimiter: str = "") -> tuple[list[str], list[str]]:
    """Paginated S3 ListObjectsV2 query over HTTPS (metadata only, zero file content)."""
    prefixes: list[str] = []
    keys: list[str] = []
    token: str | None = None
    while True:
        url = f"{NCEI_BASE_URL}?list-type=2&prefix={prefix}"
        if delimiter:
            url += f"&delimiter={delimiter}"
        if token:
            from urllib.parse import quote
            url += f"&continuation-token={quote(token, safe='')}"
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=30) as r:
            xml_bytes = r.read()
        root = ET.fromstring(xml_bytes)
        prefixes.extend(el.text for el in root.findall(".//s3:CommonPrefixes/s3:Prefix", S3_NS) if el.text)
        keys.extend(el.text for el in root.findall(".//s3:Contents/s3:Key", S3_NS) if el.text)
        is_trunc = root.findtext("s3:IsTruncated", default="false", namespaces=S3_NS)
        if is_trunc.lower() == "true":
            token = root.findtext("s3:NextContinuationToken", default=None, namespaces=S3_NS)
            if not token:
                break
        else:
            break
    return prefixes, keys


def _read_float_var(ds: nc.Dataset, name: str) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        arr = np.ma.filled(ds.variables[name][:].astype(np.float64), np.nan)
    return np.asarray(arr, dtype=np.float64)


def _read_flag_var(ds: nc.Dataset, name: str, n: int) -> np.ndarray:
    if name not in ds.variables:
        return np.zeros(n, dtype=np.int16)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        arr = np.ma.filled(ds.variables[name][:], 0)
    return np.asarray(arr, dtype=np.int16)


def parse_ncei_m1m(nc_path: Path, apply_causal_shift: bool = True) -> pd.DataFrame:
    """Parse one NCEI DSCOVR m1m NetCDF-4 file with locked PREREG_v1.2.0 masking & +1 min shift."""
    with nc.Dataset(str(nc_path), "r") as ds:
        t_ms = _read_float_var(ds, "time")
        n = len(t_ms)
        ts = pd.to_datetime(t_ms, unit="ms", utc=True)
        if apply_causal_shift:
            ts = ts + pd.Timedelta(minutes=1)

        bx = _read_float_var(ds, "bx_gsm")
        by = _read_float_var(ds, "by_gsm")
        bz = _read_float_var(ds, "bz_gsm")

        bad_common = (
            (_read_flag_var(ds, "fill_flag", n) != 0)
            | (_read_flag_var(ds, "overall_quality", n) == 2)
            | (_read_flag_var(ds, "calibration_mode_flag", n) != 0)
            | (_read_flag_var(ds, "maneuver_flag", n) != 0)
            | (_read_flag_var(ds, "possible_saturation_flag", n) != 0)
        )
        for arr in (bx, by, bz):
            arr[(~np.isfinite(arr)) | (arr <= NCEI_FILL_THRESHOLD) | bad_common] = np.nan

    df = pd.DataFrame({"bx_gsm": bx, "by_gsm": by, "bz_gsm": bz}, index=ts)
    df.index.name = "timestamp_utc"
    return df


def parse_ncei_f1m(nc_path: Path, apply_causal_shift: bool = True) -> pd.DataFrame:
    """Parse one NCEI DSCOVR f1m NetCDF-4 file with locked PREREG_v1.2.0 masking & +1 min shift."""
    with nc.Dataset(str(nc_path), "r") as ds:
        t_ms = _read_float_var(ds, "time")
        n = len(t_ms)
        ts = pd.to_datetime(t_ms, unit="ms", utc=True)
        if apply_causal_shift:
            ts = ts + pd.Timedelta(minutes=1)

        v_sw = _read_float_var(ds, "proton_speed")
        n_p = _read_float_var(ds, "proton_density")

        bad_common = (
            (_read_flag_var(ds, "fill_flag", n) != 0)
            | (_read_flag_var(ds, "overall_quality", n) == 2)
            | (_read_flag_var(ds, "calibration_mode_flag", n) != 0)
            | (_read_flag_var(ds, "maneuver_flag", n) != 0)
        )
        bad_v = bad_common | (_read_flag_var(ds, "bad_proton_speed_flag", n) != 0)
        bad_n = bad_common | (_read_flag_var(ds, "bad_proton_density_flag", n) != 0)

        v_sw[(~np.isfinite(v_sw)) | (v_sw <= NCEI_FILL_THRESHOLD) | (v_sw <= 0.0) | bad_v] = np.nan
        n_p[(~np.isfinite(n_p)) | (n_p <= NCEI_FILL_THRESHOLD) | (n_p <= 0.0) | bad_n] = np.nan

    df = pd.DataFrame({"np_cm3": n_p, "v_sw_kms": v_sw}, index=ts)
    df.index.name = "timestamp_utc"
    return df


def merge_ncei_storm_1min(
    m1m_dfs: list[pd.DataFrame],
    f1m_dfs: list[pd.DataFrame],
    window_start_utc: pd.Timestamp,
    window_end_utc: pd.Timestamp,
) -> pd.DataFrame:
    """Align causally shifted NCEI m1m + f1m DataFrames onto 1-min UTC grid (no interpolation)."""
    ws = pd.Timestamp(window_start_utc)
    we = pd.Timestamp(window_end_utc)
    if ws.tzinfo is None:
        ws = ws.tz_localize("UTC")
    if we.tzinfo is None:
        we = we.tz_localize("UTC")
    grid = pd.date_range(ws.ceil("1min"), we.floor("1min"), freq="1min", tz="UTC", name="timestamp_utc")

    if m1m_dfs:
        mdf = pd.concat(m1m_dfs, axis=0)
        mdf = mdf[~mdf.index.duplicated(keep="last")].sort_index().reindex(grid)
    else:
        mdf = pd.DataFrame(np.nan, index=grid, columns=["bx_gsm", "by_gsm", "bz_gsm"])

    if f1m_dfs:
        fdf = pd.concat(f1m_dfs, axis=0)
        fdf = fdf[~fdf.index.duplicated(keep="last")].sort_index().reindex(grid)
    else:
        fdf = pd.DataFrame(np.nan, index=grid, columns=["np_cm3", "v_sw_kms"])

    out = pd.concat([mdf, fdf], axis=1)
    out["p_dyn_npa"] = P_DYN_CONST * out["np_cm3"] * (out["v_sw_kms"] ** 2)
    return out[["bx_gsm", "by_gsm", "bz_gsm", "np_cm3", "v_sw_kms", "p_dyn_npa"]]


def dates_for_window(window_start_utc: str, window_end_utc: str) -> list[str]:
    """Return sorted YYYYMMDD dates covering [window_start - 1 min, window_end]."""
    ws = pd.Timestamp(window_start_utc)
    we = pd.Timestamp(window_end_utc)
    if ws.tzinfo is None:
        ws = ws.tz_localize("UTC")
    if we.tzinfo is None:
        we = we.tz_localize("UTC")
    d0 = (ws - pd.Timedelta(minutes=1)).normalize()
    d1 = we.normalize()
    days = []
    cur = d0
    while cur <= d1:
        days.append(cur.strftime("%Y%m%d"))
        cur += pd.Timedelta(days=1)
    return days


def check_holdout_existence(holdout_rows: list[dict[str, str]]) -> dict[str, Any]:
    """Metadata-ONLY existence check (S3 ListObjectsV2 / HEAD; zero file contents downloaded)."""
    # Cache month listings to avoid redundant requests
    month_cache: dict[str, list[str]] = {}

    def _keys_for(prefix: str) -> list[str]:
        if prefix not in month_cache:
            try:
                _, keys = s3_list_keys(prefix, delimiter="")
                month_cache[prefix] = keys
            except Exception:
                month_cache[prefix] = []
        return month_cache[prefix]

    # Discover SOLAR-1 sub-prefixes (directory listing only)
    s1_swips_subs, _ = s3_list_keys(SOLAR1_SWIPS_PREFIX, delimiter="/")
    s1_mag_subs, _ = s3_list_keys(SOLAR1_MAG_PREFIX, delimiter="/")

    results: dict[str, Any] = {
        "checked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "method": "S3 ListObjectsV2 HTTP directory listing only (zero file contents downloaded)",
        "solar1_swips_products": s1_swips_subs,
        "solar1_mag_products": s1_mag_subs,
        "events": {},
    }

    for row in holdout_rows:
        ev = row["event_id"]
        days = dates_for_window(row["window_start_utc"], row["window_end_utc"])
        dsc_f1m: dict[str, bool] = {}
        dsc_m1m: dict[str, bool] = {}
        s1_swips_found: dict[str, list[str]] = {}
        s1_mag_found: dict[str, list[str]] = {}

        for ymd in days:
            yyyy, mm, dd = ymd[:4], ymd[4:6], ymd[6:8]
            fk = _keys_for(f"{FC_1M_PREFIX}{yyyy}/{mm}/")
            mk = _keys_for(f"{MAG_1M_PREFIX}{yyyy}/{mm}/")
            dsc_f1m[ymd] = any(f"s{ymd}" in k for k in fk)
            dsc_m1m[ymd] = any(f"s{ymd}" in k for k in mk)

            for sub in s1_swips_subs:
                sk = _keys_for(f"{sub}{yyyy}/{mm}/")
                matches = [k.split("/")[-1] for k in sk if f"s{ymd}" in k or f"_{ymd}" in k]
                if matches:
                    s1_swips_found.setdefault(ymd, []).append(f"{sub.rstrip('/').split('/')[-1]}:{len(matches)}")
            for sub in s1_mag_subs:
                sk = _keys_for(f"{sub}{yyyy}/{mm}/")
                matches = [k.split("/")[-1] for k in sk if f"s{ymd}" in k or f"_{ymd}" in k]
                if matches:
                    s1_mag_found.setdefault(ymd, []).append(f"{sub.rstrip('/').split('/')[-1]}:{len(matches)}")

        results["events"][ev] = {
            "window_days": days,
            "dscovr_f1m_days_present": sum(dsc_f1m.values()),
            "dscovr_m1m_days_present": sum(dsc_m1m.values()),
            "dscovr_days_total": len(days),
            "dscovr_f1m_by_day": dsc_f1m,
            "dscovr_m1m_by_day": dsc_m1m,
            "solar1_swips_days_present": len(s1_swips_found),
            "solar1_mag_days_present": len(s1_mag_found),
            "solar1_swips_by_day": s1_swips_found,
            "solar1_mag_by_day": s1_mag_found,
        }
    return results
