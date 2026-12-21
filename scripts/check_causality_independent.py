"""Independent stdlib-only causality checker (no project package imports)."""

from __future__ import annotations

import csv
import hashlib
import math
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

SEED = 20261222
SAMPLE_COUNT = 20
REL_TOL = 1.0e-9
P_DYN_COEFF = 1.6726e-6  # m_p (1.6726219e-27 kg) * 1e6 m^-3/cm^-3 * 1e6 (m/s)^2/(km/s)^2 * 1e9 nPa/Pa
P_DYN_FORMULA = "p_dyn_npa = 1.6726e-6 * np_cm3 * (v_sw_kms ** 2)  # p_dyn [nPa], n_p [cm^-3], v_sw [km/s]"
FILL_THRESHOLD = -1.0e30
COLS = ("bx_gsm", "by_gsm", "bz_gsm", "np_cm3", "v_sw_kms", "p_dyn_npa")


def _parse_iso(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def _mean_or_nan(values: list[float]) -> float:
    return float("nan") if not values else (sum(values) / len(values))


def _load_raw_mfi(path: Path) -> list[tuple[datetime, list[float]]]:
    rows: list[tuple[datetime, list[float]]] = []
    with path.open("r", encoding="utf-8") as fh:
        for row in csv.reader(fh):
            ts = _parse_iso(row[0])
            vals = [float(x) for x in row[1:4]]
            rows.append((ts, vals))
    return rows


def _load_raw_swe(path: Path) -> list[tuple[datetime, float, float]]:
    rows: list[tuple[datetime, float, float]] = []
    with path.open("r", encoding="utf-8") as fh:
        for row in csv.reader(fh):
            ts = _parse_iso(row[0])
            rows.append((ts, float(row[1]), float(row[2])))
    return rows


def _load_stored(path: Path) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            t_key = row["timestamp_utc"]
            out[t_key] = {
                c: (float("nan") if row[c] == "" else float(row[c])) for c in COLS
            }
    return out


def _recompute_bin(
    t_target: datetime,
    mfi_rows: list[tuple[datetime, list[float]]],
    swe_rows: list[tuple[datetime, float, float]],
) -> dict[str, float]:
    t_low = t_target - timedelta(seconds=60)
    bx_l, by_l, bz_l = [], [], []
    for ts, (bx, by, bz) in mfi_rows:
        if t_low < ts <= t_target:
            if bx > FILL_THRESHOLD:
                bx_l.append(bx)
            if by > FILL_THRESHOLD:
                by_l.append(by)
            if bz > FILL_THRESHOLD:
                bz_l.append(bz)

    np_l, vp_l = [], []
    for ts, np_v, vp_v in swe_rows:
        if t_low < ts <= t_target:
            if np_v > FILL_THRESHOLD and np_v > 0.0:
                np_l.append(np_v)
            if vp_v > FILL_THRESHOLD and vp_v > 0.0:
                vp_l.append(vp_v)

    np_m = _mean_or_nan(np_l)
    vp_m = _mean_or_nan(vp_l)
    p_dyn = (
        float("nan")
        if (math.isnan(np_m) or math.isnan(vp_m))
        else P_DYN_COEFF * np_m * (vp_m ** 2)
    )
    return {
        "bx_gsm": _mean_or_nan(bx_l),
        "by_gsm": _mean_or_nan(by_l),
        "bz_gsm": _mean_or_nan(bz_l),
        "np_cm3": np_m,
        "v_sw_kms": vp_m,
        "p_dyn_npa": p_dyn,
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    mfi_path = repo_root / "data" / "raw" / "ace_pilot" / "DST0319_AC_H0_MFI.csv"
    swe_path = repo_root / "data" / "raw" / "ace_pilot" / "DST0319_AC_H0_SWE.csv"
    stored_path = repo_root / "data" / "raw" / "ace_pilot" / "DST0319_ace_1min.csv"

    mfi_rows = _load_raw_mfi(mfi_path)
    swe_rows = _load_raw_swe(swe_path)
    stored = _load_stored(stored_path)

    all_keys = sorted(stored.keys())
    # Identify bins with raw SWE samples closest to minute boundaries under right-closed
    # (t - 60 s, t] binning: exact upper edge (0 s) and closest lower/upper neighbors
    # present in the 64 s cadence phase set (1 s past open edge, 57 s / 59 s before closed edge).
    exact_00_bins: list[str] = []
    near_edge_bins: list[str] = []
    for ts, _, _ in swe_rows:
        if ts.second == 0 and ts.microsecond == 0:
            key = ts.strftime("%Y-%m-%dT%H:%M:%SZ")
            if key in stored and key not in exact_00_bins:
                exact_00_bins.append(key)
        elif ts.second in (1, 57, 59):
            # Right-edge minute covering ts
            edge = ts.replace(second=0, microsecond=0) + timedelta(minutes=1)
            key = edge.strftime("%Y-%m-%dT%H:%M:%SZ")
            if key in stored and key not in near_edge_bins:
                near_edge_bins.append(key)

    rng = random.Random(SEED)
    mandatory_pool = exact_00_bins if len(exact_00_bins) >= 2 else near_edge_bins
    forced_samples = sorted(rng.sample(mandatory_pool, 2))
    remaining = [k for k in all_keys if k not in forced_samples]
    selected = sorted(forced_samples + rng.sample(remaining, SAMPLE_COUNT - len(forced_samples)))

    max_abs: dict[str, float] = {c: 0.0 for c in COLS}
    max_rel: dict[str, float] = {c: 0.0 for c in COLS}
    nan_checked: dict[str, int] = {c: 0 for c in COLS}

    self_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    print(f"script_sha256: {self_sha}")
    print(f"seed: {SEED} | sample_count: {len(selected)} | rel_tol: {REL_TOL:.1e}")
    print(f"formula: {P_DYN_FORMULA}")
    print(
        f"exact_00_swe_bins={len(exact_00_bins)} | "
        f"near_edge_64s_swe_bins={len(near_edge_bins)} | "
        f"forced_boundary_samples={forced_samples}"
    )

    for key in selected:
        t_target = _parse_iso(key)
        recomp = _recompute_bin(t_target, mfi_rows, swe_rows)
        st_row = stored[key]
        tag = " [64s-edge]" if (key in exact_00_bins or key in near_edge_bins) else ""
        print(f"  {key}{tag}")
        for c in COLS:
            rv, sv = recomp[c], st_row[c]
            if math.isnan(rv) and math.isnan(sv):
                nan_checked[c] += 1
                continue
            assert not (math.isnan(rv) or math.isnan(sv)), f"NaN mismatch at {key} {c}: {rv} vs {sv}"
            abs_d = abs(rv - sv)
            rel_d = abs_d / max(1.0, abs(rv))
            max_abs[c] = max(max_abs[c], abs_d)
            max_rel[c] = max(max_rel[c], rel_d)
            assert rel_d < REL_TOL, f"Tolerance exceeded at {key} {c}: rel={rel_d:.3e}"

    print("\nMax absolute and relative differences across all 20 sampled minutes:")
    for c in COLS:
        print(
            f"  {c:<10}: max_abs={max_abs[c]:.3e} | max_rel={max_rel[c]:.3e} | nan_matches={nan_checked[c]}"
        )


if __name__ == "__main__":
    main()
