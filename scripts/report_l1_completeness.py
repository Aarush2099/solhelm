"""DST0319 L1 completeness report with cadence_empty vs fill_induced breakdown (read-only on data)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from solhelm.data.solar_wind import load_and_resample_ace_files

RAW = ROOT / "data" / "raw" / "ace_pilot"
FILL = -1.0e30

def raw_flags(path, cols, positive_only):
    d = pd.read_csv(path, header=None, names=["t"] + cols)
    d["ts"] = pd.to_datetime(d.t, utc=True)
    return d

mfi = raw_flags(RAW / "DST0319_AC_H0_MFI.csv", ["bx", "by", "bz"], ())
swe = raw_flags(RAW / "DST0319_AC_H0_SWE.csv", ["np", "vp"], ("np", "vp"))

grid = load_and_resample_ace_files(RAW / "DST0319_AC_H0_MFI.csv", RAW / "DST0319_AC_H0_SWE.csv",
                                   "1998-02-17T00:30:00Z", "1998-02-19T00:29:00Z")

def bin_counts(src, col, positive_only, g):
    ts = src.ts
    # bin label = right edge: sample s belongs to bin ceil_to_minute(s) if s is not on a minute, else s (right-closed)
    lab = ts.dt.ceil("1min")
    v = src[col]
    valid = v > FILL
    if positive_only:
        valid &= v > 0
    present = pd.Series(1, index=lab).groupby(level=0).sum().reindex(g.index, fill_value=0)
    nvalid = pd.Series(valid.astype(int).values, index=lab).groupby(level=0).sum().reindex(g.index, fill_value=0)
    return present, nvalid

series = {
    "bz_gsm": (mfi, "bz", False),
    "v_sw_kms": (swe, "vp", True),
    "np_cm3": (swe, "np", True),
}
flags = {}
for name, (src, col, pos) in series.items():
    present, nvalid = bin_counts(src, col, pos, grid)
    nanmask = grid[name].isna()
    cadence_empty = nanmask & (present == 0)
    fill_induced = nanmask & (present > 0) & (nvalid == 0)
    other = nanmask & ~(cadence_empty | fill_induced)
    flags[name] = (cadence_empty, fill_induced, other)

onset = pd.Timestamp("1998-02-18T00:29:30Z")
windows = {
    "protocol core [onset-6h, end] as in MANIFEST (18:30:00..00:29:00)": ("1998-02-17T18:30:00Z", "1998-02-18T00:29:00Z"),
    "task core [onset-6h, window_end] (18:29:30..19T00:29:30)": ("1998-02-17T18:29:30Z", "1998-02-19T00:29:30Z"),
    "post-onset audit [onset, window_end]": ("1998-02-18T00:29:30Z", "1998-02-19T00:29:30Z"),
    "full padded window grid": ("1998-02-17T00:30:00Z", "1998-02-19T00:29:00Z"),
    "main-phase [onset-6h, end+6h] (end==onset)": ("1998-02-17T18:29:30Z", "1998-02-18T06:29:30Z"),
}
for wname, (a, b) in windows.items():
    sel = (grid.index >= pd.Timestamp(a)) & (grid.index <= pd.Timestamp(b))
    n = int(sel.sum())
    print(f"--- {wname}: rows={n}")
    print(f"  {'var':<9} {'valid':>6} {'valid%':>8} {'masked':>7} {'cadence_empty_bins':>19} {'fill_induced_nan_bins':>22} {'other':>6}")
    for name in series:
        ce, fi, ot = flags[name]
        v = int(grid.loc[sel, name].notna().sum())
        print(f"  {name:<9} {v:>6} {100*v/n:>8.2f} {n-v:>7} {int(ce[sel].sum()):>19} {int(fi[sel].sum()):>22} {int(ot[sel].sum()):>6}")
