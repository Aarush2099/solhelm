"""EURHOM 1.0, Fig 1 and Table 1, cells 25 and 3 (see configs/default.yaml)."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from scripts.reproduce import verify_all_manifests
from scripts.run_phase7b1 import _fir_run, load_ott_df
from solhelm.config import REPO_ROOT as ROOT
from solhelm.config import load_config
from solhelm.data.supermag import mask_supermag_sentinels
from solhelm.risk.exposure import NOTICE, Engine
from solhelm.sim.impedance import b_to_e_causal
from solhelm.sim.layered_earth import (
    QUEBEC_1D_LAYERS,
    EarthLayer,
    build_layered_earth_fir,
)

RAW = ROOT / "data/raw"
OUT = RAW / "risk_v1/eu_conductivity_transferability.json"
SCHEDULE = "demo/DST0429_k1.18_split0_T3_t3848_nh5.csv"


def read(p):
    return json.loads((RAW / p).read_bytes())


def field(bn, be, layers, taps, cfg):
    z = cfg["impedance"]
    kernel = build_layered_earth_fir(
        layers, z["dt_seconds"], taps, cfg["eu_transfer"]["fft_size"], z["mu_0_H_per_m"]
    )
    return _fir_run(bn, be, kernel, z["dt_seconds"])


def simulate(name):
    cfg = load_config()
    profile = cfg["eu_transfer"]["profiles"][name]
    layers = [EarthLayer(km * 1000 if km else None, r) for km, r in profile["layers"]]
    ott = next(
        x
        for x in read("MANIFEST.json")["raw_files"]
        if x.get("station") == "OTT" and x["event_id"] == "DST0429"
    )
    path = ROOT / ott["file_path"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == ott["sha256"]
    obs = load_ott_df(path)
    schedule = pd.read_csv(RAW / SCHEDULE, index_col="timestamp_utc", parse_dates=True)
    obs = obs.reindex(pd.date_range(obs.index.min(), obs.index.max(), freq="min"))
    bn, be = mask_supermag_sentinels(
        obs.bn_nez_nt.to_numpy(float), obs.be_nez_nt.to_numpy(float)
    )
    taps = read("physics_realism_layered_earth_v2.json")["selected_quebec_num_taps"]
    idx = obs.index.get_indexer(schedule.index)
    assert min(idx) >= 0

    def magnitude(pair):
        return np.hypot(*pair)[idx]

    uniform = magnitude(b_to_e_causal(bn, be, cfg))
    quebec = magnitude(field(bn, be, QUEBEC_1D_LAYERS, taps, cfg))
    ref = read("geology_threshold.json")
    assert (
        round(np.nanmax(uniform), 4) == ref["uniform_1e4_peak_e_vkm"]
        and round(np.nanmax(quebec), 4) == ref["quebec_1d_peak_e_vkm"]
    )
    n, e = field(bn, be, layers, taps, cfg)
    mag = magnitude((n, e))
    az = np.degrees(np.arctan2(e[idx], n[idx]))
    assert np.isfinite(mag).all() and schedule.blocker_state_solhelm.isin([0, 1]).all()
    engine = Engine(read("demo/summary_nh5.json"))
    results = [[], []]
    for j, (v, a, armed) in enumerate(
        zip(mag, az, schedule.blocker_state_solhelm, strict=True)
    ):
        u = engine.point("Unblocked", v, a)
        if u["status"] != "converged":
            engine.reset()
        s = engine.point("T3", v, a) if armed else u
        if s["status"] != "converged":
            engine.reset()
        for rows, x in zip(results, [u, s]):
            rows.append((x["peak_a_ph"], x["v_min_pu"]))
        if j % 1000 == 0:
            print(name, j, flush=True)

    def stats(rows):
        return {
            "peak_a_ph": round(max(x for x, _ in rows), 6),
            "min_pu": round(min(v for _, v in rows if v is not None), 8),
            "nc": sum(v is None for _, v in rows),
        }

    def compare(other):
        return {
            "ratio": round(mag.max() / np.nanmax(other), 6),
            "pearson": round(pd.Series(mag).corr(pd.Series(other)), 6),
        }

    return dict(
        name=name,
        **profile,
        peak_vkm=round(mag.max(), 6),
        utc=schedule.index[mag.argmax()].isoformat(),
        minutes=len(mag),
        uniform=compare(uniform),
        quebec=compare(quebec),
        unblocked=stats(results[0]),
        scheduled=stats(results[1]),
    )


def run():
    if verify_all_manifests() != (99, 99, []):
        raise ValueError("Locked inputs failed")
    cfg = load_config()
    with ProcessPoolExecutor(max_workers=2) as pool:
        profiles = list(pool.map(simulate, cfg["eu_transfer"]["profiles"]))
    data = {
        "disclaimer": NOTICE,
        "profiles": profiles,
        "taps": read("physics_realism_layered_earth_v2.json")[
            "selected_quebec_num_taps"
        ],
        "k": cfg["risk_v1"]["k_ref"],
        "conductivity": cfg["impedance"]["earth_conductivity_S_per_m"],
        "source": "Ádám et al. (2012), EURISGIC EURHOM 1.0, Figure 1 and Table 1",
        "url": "https://real.mtak.hu/2957/1/EURHOM_1.0_dat.pdf",
        "doi": "10.1556/AGeod.47.2012.4.1",
        "pdf_sha256": "129ab97cb62a623b1fe2386101f1f28d696465e0d658f15a24dee48fb4b352ba",
        "method": "Ottawa Gannon forcing, causal Wait FIR at the Quebec reference length. No separate European convergence claim. Ratios compare peak magnitudes and Pearson r compares minute magnitudes. Synthetic grid, split off, fixed original T3 dispatch, no local reforecast.",
        "transfer": [
            "Audit direction at fixed field magnitude",
            "Verify placement against KCL redistribution",
            "Test Mondrian tail alerting after local validation",
            "Scale impedance with layered geology",
        ],
        "required": [
            "TSO 380/400 kV meshed topology and line resistances",
            "Substation earthing and neutral measurements",
            "Autotransformer, offshore wind GSU and HVDC converter transformer specifications",
            "Nordic and continental electrojet gradients and local magnetic records",
        ],
    }
    OUT.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
        newline="\n",
    )


if __name__ == "__main__":
    run()
