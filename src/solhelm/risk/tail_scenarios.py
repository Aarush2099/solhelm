"""Stationary catalog model and separate deterministic field scenarios."""

import json

import numpy as np
import pandas as pd
from scipy.stats import genpareto

from solhelm.app_data import SEALED_HOLDOUT_IDS
from solhelm.config import REPO_ROOT

from .exposure import NOTICE


def catalog():
    root = REPO_ROOT / "data/catalog"
    cutoff = json.loads((root / "build_manifest.json").read_bytes())[
        "provisional_cutoff_utc"
    ]
    if cutoff != "2025-12-21T19:18:05Z":
        raise ValueError("Review changed catalog cutoff")
    df = pd.read_csv(root / "events_dst_le_m100.csv")
    onset = pd.to_datetime(df.onset_utc, utc=True)
    selected = df.loc[
        df.provisional.str.strip().str.lower().eq("no") & (onset < pd.Timestamp(cutoff))
    ]
    if SEALED_HOLDOUT_IDS.intersection(selected.event_id):
        raise ValueError("Sealed catalog entry")
    return selected


def evt(r):
    df = catalog()
    years = pd.to_datetime(df.onset_utc, utc=True).dt.year
    span = int(years.max() - years.min() + 1)
    u = r["dst_threshold_nt"]
    excess = df.minimum_dst_nT.abs().to_numpy() - u
    excess = excess[excess > 0]
    rate = len(excess) / span
    periods = np.array(r["periods_years"])

    def fit(x):
        shape, _, scale = genpareto.fit(x, floc=0)
        return u + genpareto.isf(1 / (periods * rate), shape, scale=scale), shape, scale

    point, shape, scale = fit(excess)
    rng = np.random.default_rng(r["seed"])
    draws = np.array(
        [fit(rng.choice(excess, len(excess)))[0] for _ in range(r["resamples"])]
    )
    lo, hi = np.percentile(draws, [5, 95], axis=0)
    return {
        "disclaimer": NOTICE,
        "events": len(df),
        "first_year": int(years.min()),
        "last_year": int(years.max()),
        "years": span,
        "threshold_nt": u,
        "exceedances": len(excess),
        "rate_per_year": rate,
        "shape": shape,
        "scale_nt": scale,
        "seed": r["seed"],
        "resamples": len(draws),
        "method": "Strict excesses only. Inclusive calendar years approximate exposure including partial endpoints. Rate = strict storm count / years. GPD location fixed at zero. Return level = threshold + inverse survival at 1/(rate x period). Event bootstrap percentile 90% intervals condition on fixed rate and stationary independent excesses. Upper-tail intervals are wide. Periods longer than coverage extrapolate. No Dst-to-field conversion.",
        "levels": [
            {"years": int(y), "estimate_nt": m, "lo_nt": a, "hi_nt": b}
            for y, m, a, b in zip(periods, point, lo, hi)
        ],
    }


def scenarios(engine, exposure, geo):
    r = engine.r
    ref = r["benchmark_vkm"]
    base = [
        x for x in exposure["polar"] if x["fleet"] == "Unblocked" and x["e_vkm"] == ref
    ]
    worst = max(base, key=lambda x: round(x["peak_a_ph"], 10))["azimuth_deg"]
    tiers = {
        "Gannon May 2024 uniform field peak": geo["uniform_1e4_peak_e_vkm"],
        "NERC TPL-007-4 century benchmark": ref,
        "1989 Quebec-class illustrative scaling": r["quebec_stress_vkm"],
        "Carrington-class illustrative upper bound": r["extreme_vkm"],
    }
    rows = []
    for fleet in engine.fleets:
        for angle in dict.fromkeys([worst, 0, 90]):
            for name, target in tiers.items():
                engine.reset()
                for e in [*np.arange(r["step_vkm"], target, r["step_vkm"]), target]:
                    row = engine.point(fleet, e, angle)
                    if row["status"] != "converged":
                        break
                rows.append(dict(row, scenario=name, target_vkm=target))
    return {
        "disclaimer": NOTICE,
        "worst_deg": worst,
        "rows": rows,
        "method": "Common worst direction maximizes unblocked transformer current at benchmark field. Other directions are north and east. Static fleets, no switching. Each NR path starts at solved zero field. On failure e_vkm is first failed step, voltage is null. No CPF module in pandapower. Failure is not evidence of collapse.",
    }
