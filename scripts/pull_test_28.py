"""Pull, causally resample, merge, and audit the 28 Primary Test storms (2017-2025).

Follows STORM_PROTOCOL.md v1.1.4 §8.4 strictly:
  - Magnetic field priority: DSCOVR_H0_MAG (GSE->GSM rotated, FLAG1==0) -> AC_H0_MFI -> WI_H0_MFI@0
  - Plasma priority: DSCOVR_H1_FC (DQF==0, <= 2019-06-27) -> AC_H0_SWE -> WI_H1_SWE
  - Wind allowed ONLY when live WI_OR_PRE satisfies X_GSE_RE = GSE_POS[0]/6371.2 >= 150.0
  - SuperMAG OTT with 2 h FIR lead-in, sentinel-masked in both components
  - Provisional Holdout (DST0445-DST0447, onset >= 2025-12-21T19:18:05Z) strictly excluded.
  - Never prints SUPERMAG_USER_ID.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from solhelm.config import load_config
from solhelm.data.solar_wind import resample_l1_causal_1min
from solhelm.data.supermag import append_manifest, mask_supermag_sentinels, pull_station
from solhelm.sim.impedance import b_to_e_causal

HAPI_DATA = "https://cdaweb.gsfc.nasa.gov/hapi/data"
DSCOVR_FC_STOP = pd.Timestamp("2019-06-27T23:58:59Z")
EARTH_RADIUS_KM = 6371.2
TEST_RAW_DIR = REPO / "data/raw/test_l1"
TEST_1M_DIR = REPO / "data/raw/test_1min"
MANIFEST_PATH = REPO / "data/raw/MANIFEST.json"
SUMMARY_PATH = REPO / "data/raw/test_28_summary.json"
TIER_LADDER = (2.086, 3.848, 4.300, 5.400, 6.258, 6.900, 8.800, 9.600, 11.100, 15.500)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gse_to_gsm_vec(ts: pd.DatetimeIndex, bx: np.ndarray, by: np.ndarray, bz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotate vectors from GSE to GSM via Hapgood (1992) T5 with IGRF-13 secular dipole pole."""
    mjd = (ts - pd.Timestamp("1858-11-17T00:00:00Z")).total_seconds().to_numpy(dtype=np.float64) / 86400.0
    T0 = (mjd - 51544.5) / 36525.0
    utc_hr = (ts.hour + ts.minute / 60.0 + (ts.second + ts.microsecond * 1e-6) / 3600.0).to_numpy(dtype=np.float64)
    year = 2000.0 + T0 * 100.0

    # IGRF-13/14 north geomagnetic dipole pole interpolation (2015-2026)
    phi_d = np.radians(np.interp(year, [2015.0, 2020.0, 2025.0, 2030.0], [80.37, 80.65, 80.90, 81.10]))
    lam_d = np.radians(np.interp(year, [2015.0, 2020.0, 2025.0, 2030.0], [-72.60, -72.68, -72.80, -72.90]))

    qx = np.cos(phi_d) * np.cos(lam_d)
    qy = np.cos(phi_d) * np.sin(lam_d)
    qz = np.sin(phi_d)

    theta0 = np.radians(100.461 + 36000.770 * T0 + 15.04107 * utc_hr)
    M = np.radians(357.528 + 35999.050 * T0 + 0.04107 * utc_hr)
    lam_mean = np.radians(280.460 + 36000.772 * T0 + 0.04107 * utc_hr)
    lam_s = lam_mean + np.radians((1.915 - 0.0048 * T0) * np.sin(M) + 0.020 * np.sin(2.0 * M))
    eps = np.radians(23.439 - 0.013 * T0)

    # GEO -> GEI: rot_z(-theta0)
    ct, st = np.cos(-theta0), np.sin(-theta0)
    g1x = ct * qx + st * qy
    g1y = -st * qx + ct * qy
    g1z = qz

    # GEI -> GSE: rot_z(lam_s) @ rot_x(eps)
    ce, se = np.cos(eps), np.sin(eps)
    e1x = g1x
    e1y = ce * g1y + se * g1z
    e1z = -se * g1y + ce * g1z
    cs, ss = np.cos(lam_s), np.sin(lam_s)
    # q_gse y, z
    qy_gse = -ss * e1x + cs * e1y
    qz_gse = e1z
    psi = np.arctan2(qy_gse, qz_gse)

    cp, sp = np.cos(psi), np.sin(psi)
    by_gsm = by * cp - bz * sp
    bz_gsm = by * sp + bz * cp
    return bx.copy(), by_gsm, bz_gsm


def fetch_hapi_csv(ev: str, dataset_id: str, params: str, t_min: str, t_max: str, out_path: Path) -> dict | None:
    """Download CDAWeb HAPI CSV (resumable if file exists). Returns provenance dict or None."""
    query = urllib.parse.urlencode({
        "id": dataset_id,
        "parameters": params,
        "time.min": t_min,
        "time.max": t_max,
    })
    url = f"{HAPI_DATA}?{query}"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size > 0:
        lines = out_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return {
            "event_id": ev,
            "partition": "test_primary",
            "dataset_id": dataset_id,
            "parameters": params,
            "file_path": out_path.relative_to(REPO).as_posix(),
            "request_url": url,
            "sha256": sha256_file(out_path),
            "size_bytes": out_path.stat().st_size,
            "row_count": len(lines),
            "retrieved_utc": datetime.fromtimestamp(out_path.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "cached": True,
        }

    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "solhelm-research/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = resp.read()
            retrieved_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            out_path.write_bytes(raw)
            lines = raw.decode("utf-8", errors="replace").splitlines()
            return {
                "event_id": ev,
                "partition": "test_primary",
                "dataset_id": dataset_id,
                "parameters": params,
                "file_path": out_path.relative_to(REPO).as_posix(),
                "request_url": url,
                "sha256": sha256_file(out_path),
                "size_bytes": len(raw),
                "row_count": len(lines),
                "retrieved_utc": retrieved_utc,
            }
        except urllib.error.HTTPError as exc:
            if exc.code in (400, 404):
                print(f"    [WARN] {ev} {dataset_id}: HTTP {exc.code} (no data)", flush=True)
                return None
            if attempt == 2:
                print(f"    [WARN] {ev} {dataset_id}: HTTP {exc.code} after 3 attempts", flush=True)
                return None
            time.sleep(2 ** attempt)
        except Exception as exc:
            if attempt == 2:
                print(f"    [WARN] {ev} {dataset_id}: {exc}", flush=True)
                return None
            time.sleep(2 ** attempt)
    return None


def safe_read_csv(path: Path, names: list[str]) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=names)
    try:
        first_char = path.read_text(encoding="utf-8", errors="replace").lstrip()[:1]
        if first_char == "{":
            # CDAWeb HAPI 1201 ("OK - no data for time range") JSON envelope
            return pd.DataFrame(columns=names)
        df = pd.read_csv(path, header=None, names=names, on_bad_lines="skip")
        if df.empty:
            return pd.DataFrame(columns=names)
        for c in names[1:]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        return df
    except Exception:
        return pd.DataFrame(columns=names)


def load_resamp_dscovr_mag(path: Path, g_start: pd.Timestamp, g_end: pd.Timestamp) -> pd.DataFrame:
    df = safe_read_csv(path, ["timestamp_utc", "bx", "by", "bz", "flag"])
    if df.empty:
        return pd.DataFrame(index=pd.date_range(g_start, g_end, freq="1min", tz="UTC"), columns=["bx_gsm", "by_gsm", "bz_gsm"], dtype=float)
    df["ts"] = pd.to_datetime(df["timestamp_utc"], utc=True, errors="coerce")
    df = df.dropna(subset=["ts"])
    bad = (df["flag"] != 0) | (df["bx"] <= -1e30) | (df["by"] <= -1e30) | (df["bz"] <= -1e30)
    df = df[~bad].copy()
    if df.empty:
        return pd.DataFrame(index=pd.date_range(g_start, g_end, freq="1min", tz="UTC"), columns=["bx_gsm", "by_gsm", "bz_gsm"], dtype=float)
    bx_g, by_g, bz_g = gse_to_gsm_vec(
        pd.DatetimeIndex(df["ts"]),
        df["bx"].to_numpy(dtype=np.float64),
        df["by"].to_numpy(dtype=np.float64),
        df["bz"].to_numpy(dtype=np.float64),
    )
    df["bx_gsm"], df["by_gsm"], df["bz_gsm"] = bx_g, by_g, bz_g
    return resample_l1_causal_1min(df[["timestamp_utc", "bx_gsm", "by_gsm", "bz_gsm"]], ["bx_gsm", "by_gsm", "bz_gsm"], g_start, g_end)


def load_resamp_bgsm(path: Path, g_start: pd.Timestamp, g_end: pd.Timestamp) -> pd.DataFrame:
    df = safe_read_csv(path, ["timestamp_utc", "bx_gsm", "by_gsm", "bz_gsm"])
    if df.empty:
        return pd.DataFrame(index=pd.date_range(g_start, g_end, freq="1min", tz="UTC"), columns=["bx_gsm", "by_gsm", "bz_gsm"], dtype=float)
    return resample_l1_causal_1min(df, ["bx_gsm", "by_gsm", "bz_gsm"], g_start, g_end)


def load_resamp_dscovr_fc(path: Path, g_start: pd.Timestamp, g_end: pd.Timestamp) -> pd.DataFrame:
    df = safe_read_csv(path, ["timestamp_utc", "dqf", "vx", "vy", "vz", "np_cm3"])
    if df.empty:
        return pd.DataFrame(index=pd.date_range(g_start, g_end, freq="1min", tz="UTC"), columns=["np_cm3", "v_sw_kms"], dtype=float)
    bad = (df["dqf"] != 0) | (df["vx"] <= -1e30) | (df["vy"] <= -1e30) | (df["vz"] <= -1e30) | (df["np_cm3"] <= -1e30) | (df["np_cm3"] <= 0.0)
    df.loc[bad, ["vx", "vy", "vz", "np_cm3"]] = np.nan
    df["v_sw_kms"] = np.sqrt(df["vx"] ** 2 + df["vy"] ** 2 + df["vz"] ** 2)
    df.loc[df["v_sw_kms"] <= 0.0, "v_sw_kms"] = np.nan
    return resample_l1_causal_1min(df[["timestamp_utc", "np_cm3", "v_sw_kms"]], ["np_cm3", "v_sw_kms"], g_start, g_end, positive_only_cols=("np_cm3", "v_sw_kms"))


def load_resamp_ace_swe(path: Path, g_start: pd.Timestamp, g_end: pd.Timestamp) -> pd.DataFrame:
    df = safe_read_csv(path, ["timestamp_utc", "np_cm3", "v_sw_kms"])
    if df.empty:
        return pd.DataFrame(index=pd.date_range(g_start, g_end, freq="1min", tz="UTC"), columns=["np_cm3", "v_sw_kms"], dtype=float)
    return resample_l1_causal_1min(df, ["np_cm3", "v_sw_kms"], g_start, g_end, positive_only_cols=("np_cm3", "v_sw_kms"))


def load_resamp_wind_swe(path: Path, g_start: pd.Timestamp, g_end: pd.Timestamp) -> pd.DataFrame:
    df = safe_read_csv(path, ["timestamp_utc", "fit_flag", "v_sw_kms", "np_cm3"])
    if df.empty:
        return pd.DataFrame(index=pd.date_range(g_start, g_end, freq="1min", tz="UTC"), columns=["np_cm3", "v_sw_kms"], dtype=float)
    # Per CDAWeb WI_H1_SWE metadata: V fill=99999.9, Np fill=100000.0, fit_flag fill=-128 (0=bad)
    bad_f = df["fit_flag"].isna() | (df["fit_flag"] <= 0)
    df.loc[bad_f | (df["v_sw_kms"] <= 0.0) | (df["v_sw_kms"] >= 99990.0), "v_sw_kms"] = np.nan
    df.loc[bad_f | (df["np_cm3"] <= 0.0) | (df["np_cm3"] >= 99990.0), "np_cm3"] = np.nan
    return resample_l1_causal_1min(df[["timestamp_utc", "np_cm3", "v_sw_kms"]], ["np_cm3", "v_sw_kms"], g_start, g_end, positive_only_cols=("np_cm3", "v_sw_kms"))


def check_wind_xgse(path: Path) -> tuple[bool, float | None]:
    df = safe_read_csv(path, ["timestamp_utc", "x_km", "y_km", "z_km"])
    if df.empty:
        return False, None
    x_valid = df["x_km"].where(df["x_km"] > -1e30).dropna()
    if x_valid.empty:
        return False, None
    x_re_min = float(x_valid.min() / EARTH_RADIUS_KM)
    return x_re_min >= 150.0, round(x_re_min, 2)


def main() -> None:
    cfg = load_config()
    cat = pd.read_csv(REPO / "data/catalog/events_dst_le_m100.csv")
    cat["onset"] = pd.to_datetime(cat["onset_utc"], utc=True)
    test_ev = cat[(cat["onset"] >= "2017-01-01T00:00:00Z") & (cat["onset"] < "2025-12-21T19:18:05Z")].copy()
    assert len(test_ev) == 28, len(test_ev)
    assert {"DST0445", "DST0446", "DST0447"}.isdisjoint(set(test_ev["event_id"]))

    TEST_RAW_DIR.mkdir(parents=True, exist_ok=True)
    TEST_1M_DIR.mkdir(parents=True, exist_ok=True)

    # Record FIRST_TEST_DOWNLOAD_UTC strictly before first HTTP call
    first_dl_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if "test_first_opened_utc" in man:
        first_dl_utc = man["test_first_opened_utc"]
    else:
        man["test_first_opened_utc"] = first_dl_utc
        MANIFEST_PATH.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    print(f"FIRST_TEST_DOWNLOAD_UTC = {first_dl_utc}", flush=True)

    ott_existing = {e["event_id"]: e for e in json.loads(MANIFEST_PATH.read_text(encoding="utf-8")).get("raw_files", []) if e.get("station") == "OTT"}
    new_manifest_entries: list[dict] = []
    summary_rows: list[dict] = []
    all_e_vals: list[np.ndarray] = []

    for r in test_ev.itertuples(index=False):
        ev = str(r.event_id)
        onset = pd.Timestamp(r.onset_utc)
        ws = pd.Timestamp(r.window_start_utc)
        we = pd.Timestamp(r.window_end_utc)
        core_end = we - pd.Timedelta(hours=24)
        core_start = (onset - pd.Timedelta(hours=6)).ceil("1min")
        g_start = ws.ceil("1min")
        g_end = we.floor("1min")
        t_min_str = (g_start - pd.Timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        t_max_str = g_end.strftime("%Y-%m-%dT%H:%M:%SZ")
        ev_dir = TEST_RAW_DIR / ev

        print(f"[{ev}] onset={onset.strftime('%Y-%m-%dT%H:%M:%SZ')} win=[{g_start.strftime('%Y-%m-%dT%H:%M')}, {g_end.strftime('%Y-%m-%dT%H:%M')}]", flush=True)

        # 1. Pull L1 datasets
        prov_list = []
        dsc_mag_p = ev_dir / f"{ev}_DSCOVR_H0_MAG.csv"
        p_dm = fetch_hapi_csv(ev, "DSCOVR_H0_MAG", "B1GSE,FLAG1", t_min_str, t_max_str, dsc_mag_p)
        if p_dm: prov_list.append(p_dm)

        dsc_fc_p = ev_dir / f"{ev}_DSCOVR_H1_FC.csv"
        p_df = None
        if ws <= DSCOVR_FC_STOP:
            p_df = fetch_hapi_csv(ev, "DSCOVR_H1_FC", "DQF,V_GSE,Np", t_min_str, t_max_str, dsc_fc_p)
            if p_df: prov_list.append(p_df)

        ace_mfi_p = ev_dir / f"{ev}_AC_H0_MFI.csv"
        p_am = fetch_hapi_csv(ev, "AC_H0_MFI", "BGSM", t_min_str, t_max_str, ace_mfi_p)
        if p_am: prov_list.append(p_am)

        ace_swe_p = ev_dir / f"{ev}_AC_H0_SWE.csv"
        p_as = fetch_hapi_csv(ev, "AC_H0_SWE", "Np,Vp", t_min_str, t_max_str, ace_swe_p)
        if p_as: prov_list.append(p_as)

        wi_or_p = ev_dir / f"{ev}_WI_OR_PRE.csv"
        p_wo = fetch_hapi_csv(ev, "WI_OR_PRE", "GSE_POS", t_min_str, t_max_str, wi_or_p)
        if p_wo: prov_list.append(p_wo)
        wind_ok, wind_xgse_min = check_wind_xgse(wi_or_p) if p_wo else (False, None)

        wi_mfi_p = ev_dir / f"{ev}_WI_H0_MFI.csv"
        wi_swe_p = ev_dir / f"{ev}_WI_H1_SWE.csv"
        if wind_ok:
            p_wm = fetch_hapi_csv(ev, "WI_H0_MFI@0", "BGSM", t_min_str, t_max_str, wi_mfi_p)
            if p_wm: prov_list.append(p_wm)
            p_ws = fetch_hapi_csv(ev, "WI_H1_SWE", "fit_flag,Proton_V_nonlin,Proton_Np_nonlin", t_min_str, t_max_str, wi_swe_p)
            if p_ws: prov_list.append(p_ws)

        # 2. Pull SuperMAG OTT (2 h FIR lead-in)
        if ev in ott_existing and (REPO / ott_existing[ev]["file_path"]).exists():
            ott_path = REPO / ott_existing[ev]["file_path"]
            ott_recs = json.loads(ott_path.read_text(encoding="utf-8"))
        else:
            sm_start = (ws - pd.Timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M")
            extent_s = int((we - (ws - pd.Timedelta(hours=2))).total_seconds()) + 60
            ott_recs, ott_prov = pull_station("OTT", sm_start, extent_s, flags="all")
            ott_prov["event_id"] = ev
            ott_prov["partition"] = "test_primary"
            prov_list.append(ott_prov)
            ott_path = REPO / ott_prov["file_path"]

        if prov_list:
            append_manifest(prov_list, key="raw_files")
            new_manifest_entries.extend(prov_list)

        # 3. Causal resampling & per-variable priority merge (v1.1.4)
        grid = pd.date_range(g_start, g_end, freq="1min", tz="UTC")
        dm = load_resamp_dscovr_mag(dsc_mag_p, g_start, g_end) if p_dm else pd.DataFrame(index=grid, columns=["bx_gsm", "by_gsm", "bz_gsm"], dtype=float)
        am = load_resamp_bgsm(ace_mfi_p, g_start, g_end) if p_am else pd.DataFrame(index=grid, columns=["bx_gsm", "by_gsm", "bz_gsm"], dtype=float)
        wm = load_resamp_bgsm(wi_mfi_p, g_start, g_end) if (wind_ok and wi_mfi_p.exists()) else pd.DataFrame(index=grid, columns=["bx_gsm", "by_gsm", "bz_gsm"], dtype=float)

        df_fc = load_resamp_dscovr_fc(dsc_fc_p, g_start, g_end) if p_df else pd.DataFrame(index=grid, columns=["np_cm3", "v_sw_kms"], dtype=float)
        asw = load_resamp_ace_swe(ace_swe_p, g_start, g_end) if p_as else pd.DataFrame(index=grid, columns=["np_cm3", "v_sw_kms"], dtype=float)
        wsw = load_resamp_wind_swe(wi_swe_p, g_start, g_end) if (wind_ok and wi_swe_p.exists()) else pd.DataFrame(index=grid, columns=["np_cm3", "v_sw_kms"], dtype=float)

        merged = pd.DataFrame(index=grid)
        merged.index.name = "timestamp_utc"

        # Magnetic field priority: DSCOVR -> ACE -> Wind
        mag_src = np.full(len(grid), "NONE", dtype=object)
        for col in ("bx_gsm", "by_gsm", "bz_gsm"):
            merged[col] = np.nan
        dm_ok = dm[["bx_gsm", "by_gsm", "bz_gsm"]].notna().all(axis=1).to_numpy()
        am_ok = am[["bx_gsm", "by_gsm", "bz_gsm"]].notna().all(axis=1).to_numpy()
        wm_ok = wm[["bx_gsm", "by_gsm", "bz_gsm"]].notna().all(axis=1).to_numpy()
        for src_name, ok_mk, src_df in (("DSCOVR", dm_ok, dm), ("ACE", am_ok, am), ("WIND", wm_ok, wm)):
            take = (mag_src == "NONE") & ok_mk
            if np.any(take):
                for col in ("bx_gsm", "by_gsm", "bz_gsm"):
                    merged.iloc[take, merged.columns.get_loc(col)] = src_df.iloc[take][col].to_numpy(dtype=np.float64)
                mag_src[take] = src_name

        # Plasma priority per variable: DSCOVR_H1_FC -> AC_H0_SWE -> WI_H1_SWE
        for col in ("np_cm3", "v_sw_kms"):
            merged[col] = np.nan
        vsw_src = np.full(len(grid), "NONE", dtype=object)
        np_src = np.full(len(grid), "NONE", dtype=object)
        for src_name, src_df in (("DSCOVR", df_fc), ("ACE", asw), ("WIND", wsw)):
            v_ok = src_df["v_sw_kms"].notna().to_numpy()
            take_v = (vsw_src == "NONE") & v_ok
            if np.any(take_v):
                merged.iloc[take_v, merged.columns.get_loc("v_sw_kms")] = src_df.iloc[take_v]["v_sw_kms"].to_numpy(dtype=np.float64)
                vsw_src[take_v] = src_name
            n_ok = src_df["np_cm3"].notna().to_numpy()
            take_n = (np_src == "NONE") & n_ok
            if np.any(take_n):
                merged.iloc[take_n, merged.columns.get_loc("np_cm3")] = src_df.iloc[take_n]["np_cm3"].to_numpy(dtype=np.float64)
                np_src[take_n] = src_name

        merged["p_dyn_npa"] = 1.6726e-6 * merged["np_cm3"] * (merged["v_sw_kms"] ** 2)
        out_l1_p = TEST_1M_DIR / f"{ev}_l1_1min.csv"
        merged.to_csv(out_l1_p)

        # 4. Completeness floors (§3.1 core [onset-6h, end], §3.2 OTT full window)
        core = merged.loc[(merged.index >= core_start) & (merged.index <= core_end.floor("1min"))]
        bz_pct = round(100.0 * float(core["bz_gsm"].notna().mean()), 2) if len(core) else 0.0
        vsw_pct = round(100.0 * float(core["v_sw_kms"].notna().mean()), 2) if len(core) else 0.0

        ott_df = pd.DataFrame({
            "timestamp_utc": pd.to_datetime([x["tval"] for x in ott_recs], unit="s", utc=True),
            "bn_nez_nt": [x["N"]["nez"] for x in ott_recs],
            "be_nez_nt": [x["E"]["nez"] for x in ott_recs],
        }).drop_duplicates(subset=["timestamp_utc"]).sort_values("timestamp_utc").set_index("timestamp_utc")
        e_grid = pd.date_range(min(ott_df.index.min(), g_start), max(ott_df.index.max(), g_end), freq="1min", tz="UTC")
        p_ott = ott_df.reindex(e_grid)
        bn, be = mask_supermag_sentinels(p_ott["bn_nez_nt"].to_numpy(float), p_ott["be_nez_nt"].to_numpy(float))
        ott_valid_s = pd.Series(~(np.isnan(bn) | np.isnan(be)), index=e_grid)
        ott_full_pct = round(100.0 * float(ott_valid_s.reindex(grid, fill_value=False).mean()), 2)

        en, ee = b_to_e_causal(bn, be, cfg)
        em_full = pd.Series(np.hypot(en, ee), index=e_grid).reindex(grid)
        max_e = round(float(em_full.max()), 3) if em_full.notna().any() else None

        reasons = []
        if bz_pct < 90.0:
            reasons.append(f"Bz={bz_pct:.2f}%<90%")
        if vsw_pct < 85.0:
            reasons.append(f"v_sw={vsw_pct:.2f}%<85%")
        if ott_full_pct < 90.0:
            reasons.append(f"OTT={ott_full_pct:.2f}%<90%")
        passed = len(reasons) == 0
        if passed and em_full.notna().any():
            all_e_vals.append(em_full.dropna().to_numpy(dtype=np.float64))

        def shares(arr: np.ndarray) -> dict[str, float]:
            n = len(arr)
            return {k: round(100.0 * float(np.sum(arr == k)) / n, 1) for k in ("DSCOVR", "ACE", "WIND", "NONE")}

        row = {
            "event_id": ev,
            "onset_utc": r.onset_utc,
            "end_utc": core_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "minimum_dst_nT": int(r.minimum_dst_nT),
            "n_win_min": len(grid),
            "n_core_min": len(core),
            "mag_shares_pct": shares(mag_src),
            "vsw_shares_pct": shares(vsw_src),
            "np_shares_pct": shares(np_src),
            "wind_gate": bool(wind_ok),
            "wind_xgse_min": wind_xgse_min,
            "bz_pct": bz_pct,
            "vsw_pct": vsw_pct,
            "ott_full_pct": ott_full_pct,
            "pass": passed,
            "reason": "; ".join(reasons) if reasons else "PASS",
            "max_e_vkm": max_e,
        }
        summary_rows.append(row)
        print(
            f"  -> MAG(D/A/W)={row['mag_shares_pct']['DSCOVR']}/{row['mag_shares_pct']['ACE']}/{row['mag_shares_pct']['WIND']} | "
            f"PLAS(D/A/W)={row['vsw_shares_pct']['DSCOVR']}/{row['vsw_shares_pct']['ACE']}/{row['vsw_shares_pct']['WIND']} | "
            f"Wg={wind_xgse_min} | Bz={bz_pct:.2f}% Vsw={vsw_pct:.2f}% OTT={ott_full_pct:.2f}% | "
            f"max|E|={max_e} | {row['reason']}",
            flush=True,
        )

    # Tail histogram across tier ladder (all valid |E| minutes of PASS storms)
    e_cat = np.concatenate(all_e_vals) if all_e_vals else np.array([], dtype=np.float64)
    tail_hist = {}
    for thr in TIER_LADDER:
        n_m = int(np.sum(e_cat >= thr))
        n_s = int(sum(1 for row in summary_rows if row["pass"] and row["max_e_vkm"] is not None and row["max_e_vkm"] >= thr))
        tail_hist[f"{thr:.3f}"] = {"minutes_ge": n_m, "storms_ge": n_s}

    n_pass = sum(1 for row in summary_rows if row["pass"])
    out = {
        "protocol_version": "v1.1.4",
        "first_test_download_utc": first_dl_utc,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_events": len(summary_rows),
        "n_pass": n_pass,
        "n_fail": len(summary_rows) - n_pass,
        "tier_ladder_tail_histogram": tail_hist,
        "rows": summary_rows,
    }
    SUMMARY_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE: {n_pass} PASS / {len(summary_rows) - n_pass} FAIL | saved {SUMMARY_PATH}", flush=True)
    print("TAIL HISTOGRAM (|E| >= thr, PASS storms):", json.dumps(tail_hist), flush=True)


if __name__ == "__main__":
    main()
