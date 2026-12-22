
"""§3.2 OTT completeness audit (>=90% over the padded +/-24 h window) with 999999 masking,
plus attribution of missing |E| minutes to raw OTT gaps vs 64-tap FIR NaN propagation."""
from __future__ import annotations
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from solhelm.config import load_config
from solhelm.sim.impedance import b_to_e_causal

cfg = load_config()
TAPS = int(cfg["impedance"]["fir_num_taps"])
SENT = 99999.0
OTT_FLOOR = 90.0
rows = json.loads((REPO_ROOT / "data/raw/batch_54_summary.json").read_text(encoding="utf-8"))
man = json.loads((REPO_ROOT / "data/raw/MANIFEST.json").read_text(encoding="utf-8"))
ott_map = {e["event_id"]: REPO_ROOT / e["file_path"] for e in man["raw_files"] if e.get("station") == "OTT"}
cat = pd.read_csv(REPO_ROOT / "data/catalog/events_dst_le_m100.csv").set_index("event_id")

def grid(a, b):
    return pd.date_range(pd.Timestamp(a).ceil("1min"), pd.Timestamp(b).floor("1min"), freq="1min", tz="UTC")

out = []
tot_missing_E = 0
for r in rows:
    ev = r["event_id"]
    recs = json.loads(ott_map[ev].read_text(encoding="utf-8"))
    df = pd.DataFrame({"t": pd.to_datetime([x["tval"] for x in recs], unit="s", utc=True),
                       "bn": [x["N"]["nez"] for x in recs], "be": [x["E"]["nez"] for x in recs]}).drop_duplicates("t").set_index("t").sort_index()
    present = pd.Series(True, index=df.index)
    sent = (df.bn.abs() >= SENT) | (df.be.abs() >= SENT) | df.bn.isna() | df.be.isna()
    valid = ~sent
    ws, we = cat.loc[ev, "window_start_utc"], cat.loc[ev, "window_end_utc"]
    onset, end = pd.Timestamp(r["onset_utc"]), pd.Timestamp(r["end_utc"])
    full = grid(ws, we)
    main = grid(onset - pd.Timedelta(hours=6), end + pd.Timedelta(hours=6))
    vf = valid.reindex(full, fill_value=False); vm = valid.reindex(main, fill_value=False)
    pf = present.reindex(full, fill_value=False)
    # |E| over padded window, computed on full pulled record
    eg = pd.date_range(df.index.min(), df.index.max(), freq="1min", tz="UTC")
    p = df.reindex(eg)
    bn = p.bn.where(~((p.bn.abs() >= SENT) | (p.be.abs() >= SENT)), np.nan).to_numpy(float)
    be = p.be.where(~((p.bn.abs() >= SENT) | (p.be.abs() >= SENT)), np.nan).to_numpy(float)
    raw_bad = np.isnan(bn) | np.isnan(be)
    en, ee = b_to_e_causal(bn, be, cfg)
    em = pd.Series(np.hypot(en, ee), index=eg)
    inwin = eg.isin(full)
    e_missing = em.isna().to_numpy() & inwin
    raw_gap_in = raw_bad & inwin
    fir_prop = e_missing & ~raw_bad
    if r["pass"]:
        tot_missing_E += int(e_missing.sum())
    out.append({
        "event_id": ev, "l1_pass": r["pass"],
        "ott_full_valid": int(vf.sum()), "ott_full_n": len(full), "ott_full_pct": round(100 * float(vf.mean()), 2),
        "ott_full_absent_rows": int((~pf).sum()), "ott_full_sentinel": int((pf & ~vf).sum()),
        "ott_main_valid": int(vm.sum()), "ott_main_n": len(main), "ott_main_pct": round(100 * float(vm.mean()), 2),
        "raw_bad_full_window": int(raw_gap_in.sum()),
        "E_missing_full_window": int(e_missing.sum()),
        "E_missing_from_raw_gap": int((e_missing & raw_bad).sum()),
        "E_missing_from_FIR_propagation": int(fir_prop.sum()),
        "raw_bad_lead_in_before_window": int((raw_bad & (eg < full[0])).sum()),
    })

df = pd.DataFrame(out)
df["ott_floor_pass"] = df.ott_full_pct >= OTT_FLOOR
df["final_pass"] = df.l1_pass & df.ott_floor_pass
print("fir taps", TAPS)
print("storms with OTT full < 100%:")
print(df[df.ott_full_pct < 100].to_string(index=False))
print("total E-missing minutes over L1-passing storms:", tot_missing_E)
print("of which raw gap:", int(df[df.l1_pass].E_missing_from_raw_gap.sum()), "| FIR propagation:", int(df[df.l1_pass].E_missing_from_FIR_propagation.sum()))
print("L1 pass:", int(df.l1_pass.sum()), "| final pass:", int(df.final_pass.sum()))
print("newly failing:", df[df.l1_pass & ~df.ott_floor_pass].event_id.tolist())
df.to_json(REPO_ROOT / "data/raw/ott_floor_audit.json", orient="records", indent=2)
print()
print("ID|L1|OTT full valid/n|OTT full%|absent|sentinel|OTT main%|E missing|raw gap|FIR prop|final")
for x in df.itertuples(index=False):
    print(f"{x.event_id}|{'PASS' if x.l1_pass else 'FAIL'}|{x.ott_full_valid}/{x.ott_full_n}|{x.ott_full_pct:.2f}|{x.ott_full_absent_rows}|{x.ott_full_sentinel}|{x.ott_main_pct:.2f}|{x.E_missing_full_window}|{x.E_missing_from_raw_gap}|{x.E_missing_from_FIR_propagation}|{'PASS' if x.final_pass else 'FAIL'}")
