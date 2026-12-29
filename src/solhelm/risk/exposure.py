"""Directional exposure on a synthetic network. Case numbers are one-based."""

import numpy as np
import pandapower as pp

from solhelm.config import load_config
from solhelm.sim.gic_solver import solve_gic
from solhelm.sim.grid_env import GridEnv

NOTICE = "Illustrative research extension on synthetic case24_ieee_rts \u2014 not actuarial pricing or operational guidance."
FORMULA = (
    "Solhelm Asset Exposure Score = 100 x (0.50 C(max A/ph / screening_a) + "
    "0.30 C((v_warn_pu - minimum local voltage)/(v_warn_pu - v_policy_pu)) + "
    "0.20 fraction of directions at or above breadth_a), where C clips to [0,1]. "
    "Judgment weights emphasize current severity over voltage and breadth. "
    "Substation current is absolute neutral current divided by three, a proxy outside HV buses. "
    "With split off each transformer inherits the full bus proxy. Ratio = max / max(min, current_floor_a)."
)


class Engine:
    def __init__(self, summary):
        self.cfg = load_config()
        self.r = self.cfg["risk_v1"]
        self.grid = self.cfg["grid"]
        self.grid["k_ref_500kv"] = self.r["k_ref"]
        self.env = GridEnv(self.cfg)
        self.hv = self.env.trafo_hv_bus_idx
        assert self.hv.tolist() == [
            x["hv_bus_idx"] for x in summary["transformer_mapping"]
        ]
        self.fleets = {
            "Unblocked": [],
            **{
                k: summary["fleets"][k.removeprefix("Naive_")]["bus_indices"]
                for k in ("Naive_K3", "T2", "T3")
            },
        }
        self.net = self.env.base_net
        self.loads = [
            pp.create_load(
                self.net, int(i), p_mw=0.0, q_mvar=0.0, const_i_q_percent=100.0
            )
            for i in self.hv
        ]
        self.reset()

    def reset(self):
        self.net.load.loc[self.loads, "q_mvar"] = 0.0
        pp.runpp(self.net, algorithm="nr", init="auto", max_iteration=100, numba=False)

    def point(self, fleet, e, a):
        angle = np.deg2rad(a)
        result = solve_gic(
            self.env.gic_network,
            e * np.cos(angle),
            e * np.sin(angle),
            self.cfg,
            blocked_mask=np.isin(self.env.bus_ids, self.fleets[fleet]),
        )
        neutral = np.abs(result.substation_gic_A)
        current = neutral / 3
        hv = current[self.hv]
        self.net.load.loc[self.loads, "q_mvar"] = (
            self.env.k_per_trafo * neutral[self.hv]
        )
        try:
            pp.runpp(
                self.net, algorithm="nr", init="results", max_iteration=100, numba=False
            )
            ok = bool(self.net.converged)
        except pp.LoadflowNotConverged:
            ok = False
        v = self.net.res_bus.vm_pu.to_numpy() if ok else None
        return {
            "fleet": fleet,
            "e_vkm": float(e),
            "azimuth_deg": a,
            "status": "converged" if ok else "non_converged",
            "peak_a_ph": float(hv.max()),
            "v_min_pu": float(v.min()) if ok else None,
            "transformers_ge25": int(sum(hv >= self.r["breadth_a"])),
            "transformers_ge75": int(sum(hv >= self.r["screening_a"])),
            "buses_lt094": int(sum(v < self.r["watch_pu"])) if ok else None,
            "buses_lt092": int(sum(v < self.grid["v_policy_pu"])) if ok else None,
            "bus_a_ph": current.tolist(),
            "bus_pu": v.tolist() if ok else None,
        }

    def sweep(self):
        polar = []
        cards = []
        for fleet in self.fleets:
            for e in (self.r["unit_vkm"], self.r["benchmark_vkm"]):
                rows = []
                for a in range(0, 360, self.r["azimuth_step_deg"]):
                    row = self.point(fleet, e, a)
                    if row["status"] != "converged":
                        raise RuntimeError(f"non_converged at {fleet}, {e}, {a}")
                    rows.append(row)
                polar.extend(rows)
                for i in self.env.bus_ids:
                    card = self.card(rows, int(i))
                    cards.append(card)
                    for j in np.flatnonzero(self.hv == i):
                        cards.append(dict(card, asset=f"T{j}"))
        return {
            "disclaimer": NOTICE,
            "formula": FORMULA,
            "parameters": dict(
                self.r,
                v_warn_pu=self.grid["v_warn_pu"],
                v_policy_pu=self.grid["v_policy_pu"],
                split=False,
            ),
            "fleet_case_buses": {
                f: [i + 1 for i in ids] for f, ids in self.fleets.items()
            },
            "transformer_case_buses": (self.hv + 1).tolist(),
            "polar": polar,
            "scorecard": cards,
        }

    def card(self, rows, i):
        amps = np.array([x["bus_a_ph"][i] for x in rows])
        v = min(x["bus_pu"][i] for x in rows)
        warn = self.grid["v_warn_pu"]
        breadth = float(np.mean(amps >= self.r["breadth_a"]))
        score = 100 * (
            0.5 * np.clip(amps.max() / self.r["screening_a"], 0, 1)
            + 0.3 * np.clip((warn - v) / (warn - self.grid["v_policy_pu"]), 0, 1)
            + 0.2 * breadth
        )
        return {
            "asset": f"Bus{i + 1}",
            "case_bus": i + 1,
            "fleet": rows[0]["fleet"],
            "e_vkm": rows[0]["e_vkm"],
            "min_a_ph": float(amps.min()),
            "median_a_ph": float(np.median(amps)),
            "p95_a_ph": float(np.percentile(amps, 95)),
            "max_a_ph": float(amps.max()),
            "worst_deg": rows[int(np.argmax(amps.round(10)))]["azimuth_deg"],
            "v_min_pu": v,
            "breadth": breadth,
            "ratio": float(amps.max() / max(amps.min(), self.r["current_floor_a"])),
            "score": round(float(score), 4),
        }
