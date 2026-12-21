"""Independent stdlib-only causality checker (does not import solar_wind.py)."""

from __future__ import annotations

import csv
import hashlib
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

P_DYN_FORMULA = "p_dyn_npa = 1.6726e-6 * np_cm3 * (v_sw_kms ** 2)  # p_dyn [nPa], n_p [cm^-3], v_sw [km/s]"
P_DYN_COEFF = 1.6726e-6
FILL_THRESHOLD = -1.0e30


def _parse_iso(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def main() -> None:
    assert "solhelm.data.solar_wind" not in sys.modules
    repo_root = Path(__file__).resolve().parents[1]
    mfi_path = repo_root / "data" / "raw" / "ace_pilot" / "DST0319_AC_H0_MFI.csv"
    swe_path = repo_root / "data" / "raw" / "ace_pilot" / "DST0319_AC_H0_SWE.csv"
    stored_path = repo_root / "data" / "raw" / "ace_pilot" / "DST0319_ace_1min.csv"

    target_str = "1998-02-18T00:14:00Z"
    t_target = _parse_iso(target_str)
    t_low = t_target - timedelta(seconds=60)

    mfi_rows: list[list[float]] = []
    with mfi_path.open("r", encoding="utf-8") as fh:
        for row in csv.reader(fh):
            ts = _parse_iso(row[0])
            if t_low < ts <= t_target:
                vals = [float(x) for x in row[1:4]]
                if all(v > FILL_THRESHOLD for v in vals):
                    mfi_rows.append(vals)

    swe_np: list[float] = []
    swe_vp: list[float] = []
    with swe_path.open("r", encoding="utf-8") as fh:
        for row in csv.reader(fh):
            ts = _parse_iso(row[0])
            if t_low < ts <= t_target:
                np_val, vp_val = float(row[1]), float(row[2])
                if np_val > 0.0 and np_val > FILL_THRESHOLD:
                    swe_np.append(np_val)
                if vp_val > 0.0 and vp_val > FILL_THRESHOLD:
                    swe_vp.append(vp_val)

    np_mean = sum(swe_np) / len(swe_np)
    vp_mean = sum(swe_vp) / len(swe_vp)
    recomp = {
        "bx_gsm": sum(v[0] for v in mfi_rows) / len(mfi_rows),
        "by_gsm": sum(v[1] for v in mfi_rows) / len(mfi_rows),
        "bz_gsm": sum(v[2] for v in mfi_rows) / len(mfi_rows),
        "np_cm3": np_mean,
        "v_sw_kms": vp_mean,
        "p_dyn_npa": P_DYN_COEFF * np_mean * (vp_mean ** 2),
    }

    stored: dict[str, float] | None = None
    with stored_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["timestamp_utc"] == target_str:
                stored = {k: float(v) for k, v in row.items() if k != "timestamp_utc"}
                break

    if stored is None:
        raise RuntimeError(f"Target timestamp {target_str} not found in {stored_path}")

    assert "solhelm.data.solar_wind" not in sys.modules
    self_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    print(f"script_sha256: {self_sha}")
    print(f"formula: {P_DYN_FORMULA}")
    print(f"solhelm.data.solar_wind imported?: False")
    print(f"target_bin: ({t_low.isoformat()}, {t_target.isoformat()}]")
    print(f"mfi_valid_samples={len(mfi_rows)}, swe_valid_np={len(swe_np)}, swe_valid_vp={len(swe_vp)}")
    max_diff = 0.0
    for col in ["bx_gsm", "by_gsm", "bz_gsm", "np_cm3", "v_sw_kms", "p_dyn_npa"]:
        diff = abs(recomp[col] - stored[col])
        max_diff = max(max_diff, diff)
        print(f"  {col:<10}: recomp={recomp[col]:.15f} | stored={stored[col]:.15f} | |diff|={diff:.3e}")
    print(f"max_abs_diff_overall: {max_diff:.3e}")
    assert max_diff <= 1e-12


if __name__ == "__main__":
    main()
