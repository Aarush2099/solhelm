"""Generate the research note from the serialized dossier."""


def table(rows, fields):
    def line(values):
        return (
            "| "
            + " | ".join(
                "unavailable"
                if x is None
                else str(round(x, 6) if isinstance(x, float) else x)
                for x in values
            )
            + " |"
        )

    return "\n".join(
        [
            line(fields),
            line(["---"] * len(fields)),
            *[line(row[k] for k in fields) for row in rows],
        ]
    )


def render(d):
    p = d["parameters"]
    b = d["basis"]
    g = b["geology"]
    e = d["evt"]
    s = d["stress"]
    a = d["provenance"]
    h = b["gannon"]
    static = [x for x in s["rows"] if x["fleet"]=="T3" and x["target_vkm"]==p["extreme_vkm"]]
    buses = sorted(d["fleet_case_buses"]["T3"])
    closed = next(x for x in b["mitigation"] if x["fleet"]=="T3")
    rows = [
        x
        for x in d["scorecard"]
        if x["asset"].startswith("Bus")
        and x["case_bus"] in d["transformer_case_buses"]
        and x["e_vkm"] == p["benchmark_vkm"]
    ]
    return f"""# Directional exposure and catalog extremes

> **{d["disclaimer"]}**

Rebuild with `python scripts/build_risk_v1_data.py` from verified local inputs, then run `python -m pytest -v`. The static bundle includes derived replays and two Oasis LMF-inspired illustrative schema tables. These tables have no loss or policy terms.

## Directional exposure

The sweep uses k = {p["k_ref"]}, split = {p["split"]}, fields of {p["unit_vkm"]} and {p["benchmark_vkm"]} V/km and steps of {p["azimuth_step_deg"]} degrees clockwise from north. All {len(d["polar"])} solves converged. Case bus fleets are {d["fleet_case_buses"]}. Transformer HV buses in index order are {d["transformer_case_buses"]}.

{d["formula"]}

Screening and breadth use {p["screening_a"]} and {p["breadth_a"]} A/ph. Warning and policy voltages are {p["v_warn_pu"]} and {p["v_policy_pu"]} pu. The ratio floor is {p["current_floor_a"]} A/ph. The benchmark table gives the first current maximum on the sampled grid and the independent minimum local voltage. Near-zero blocked currents reflect the numerical floor. Their directions carry little information.

{table(rows, ["fleet", "case_bus", "min_a_ph", "median_a_ph", "p95_a_ph", "max_a_ph", "worst_deg", "v_min_pu", "ratio", "score"])}

Each direction counts simultaneous transformer exceedances at both thresholds and bus voltages below {p["watch_pu"]} and {p["v_policy_pu"]} pu. Shared HV buses count each transformer separately.

## Scalar trigger basis risk

{b["interpretation"]}

{table(b["mitigation"], ["fleet", "trigger_vkm", "static_peak_a_ph", "delta_static_peak_a_ph", "gannon_peak_a_ph", "delta_gannon_peak_a_ph", "peak_c", "delta_peak_c"])}

**Synthetic-Grid Modeling Artifact (T3 Static Sweep)** Blocking all {len(buses)} HV neutrals at case buses {", ".join(map(str,buses))} removes every modeled transformer GIC path in the {len(d["transformer_case_buses"])}-transformer case24_ieee_rts grid. Static T3 therefore gives approximately {max(x["peak_a_ph"] for x in static):.2f} A/ph and minimum voltage {min(x["v_min_pu"] for x in static):.5f} p.u. through {p["extreme_vkm"]:g} V/km. This reflects the synthetic model, not physical invulnerability. Closed-loop Gannon T3 reached {closed["gannon_peak_a_ph"]:.2f} A/ph while disarmed, when the Mondrian upper forecast was below the {closed["trigger_vkm"]} V/km trigger.

At {h["utc"]} the unblocked HV bus currents in A/ph were {", ".join(f"bus {i} = {h['case_bus_a_ph'][str(i)]:.2f}" for i in sorted(set(d["transformer_case_buses"])))}. Source is {h["source"]}. A common field can imply different local exposures. The topology fleet increases peak current while transformer fleets reduce it in this replay.

The uniform model gives {g["uniform_vkm"]} V/km versus {g["quebec_vkm"]} V/km for the converged {g["taps"]}-tap Quebec model. The latter gives an unblocked peak of {g["quebec_full"]["do_nothing_peak_ieff"]} A/ph. Geology changes the trigger input even with the same magnetic disturbance.

## Catalog return levels

{e["events"]} eligible WDC Kyoto storms span {e["first_year"]} through {e["last_year"]}. Excluding provisional and cutoff-era events leaves {e["exceedances"]} peaks strictly above {e["threshold_nt"]} nT. The annual rate is {e["rate_per_year"]:.5f}. Shape is {e["shape"]:.5f} and scale is {e["scale_nt"]:.5f} nT. The bootstrap uses {e["resamples"]} draws with seed {e["seed"]}.

{e["method"]}

{table(e["levels"], ["years", "estimate_nt", "lo_nt", "hi_nt"])}

## Static stress matrix

{s["method"]} The common angle is {s["worst_deg"]} degrees. The field increment is {p["step_vkm"]} V/km. The Gannon tier reuses the observed magnitude only. The benchmark and illustrative tiers are independent of the catalog fit.

{table(s["rows"], ["scenario", "fleet", "azimuth_deg", "target_vkm", "e_vkm", "peak_a_ph", "v_min_pu", "status"])}

## Evidence

CDAWeb {a["primary"]} passed input quality checks for {a["primary_pass"]} of {a["primary_total"]} events. NCEI {a["secondary"]} passed for {a["secondary_pass"]} of {a["secondary_total"]}. Replay {a["replay"]} and physics phase {a["physics"]} remain fixed. [Zenodo release](https://doi.org/{a["doi"]})

Conformal intervals describe {a["forecast"]}. The catalog intervals describe {a["evt"]}. {a["ablation"]}
"""
