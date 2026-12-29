"""Separate static directional maxima from historical closed-loop peaks."""

from solhelm.app_data import PRESETS, get_summary_ledger_slice

from .exposure import NOTICE


def audit(exposure, summary, thermal, layers, geo, peak):
    hero, _, trap, _ = PRESETS
    ref = exposure["parameters"]["benchmark_vkm"]
    cards = [
        c
        for c in exposure["scorecard"]
        if c["e_vkm"] == ref and c["asset"].startswith("T")
    ]
    comparison = []
    for fleet in exposure["fleet_case_buses"]:
        preset = trap if fleet == "Naive_K3" else hero
        key = "T2" if fleet == "T2" else preset.fleet_id
        policy = "do_nothing" if fleet == "Unblocked" else "solhelm_mond95"
        ledger = get_summary_ledger_slice(
            summary,
            preset.storm_id,
            preset.k_ref,
            preset.split,
            key,
            preset.threshold_vkm,
        )
        case = thermal["cases"].get(
            f"{preset.storm_id}_{key}_{preset.threshold_vkm:.3f}"
        )
        temp = (
            case["central_by_t_base_c"]["95C"]["policies"][policy]["peak_theta_h_c"]
            if case
            else None
        )
        static = max(c["max_a_ph"] for c in cards if c["fleet"] == fleet)
        row = {
            "fleet": fleet,
            "static_peak_a_ph": static,
            "gannon_peak_a_ph": ledger[policy]["peak_ieff_a_phase"],
            "peak_c": temp,
            "trigger_vkm": preset.threshold_vkm if fleet != "Unblocked" else None,
        }
        for field in ("static_peak_a_ph", "gannon_peak_a_ph", "peak_c"):
            row["delta_" + field] = (
                round(row[field] - (comparison[0] if comparison else row)[field], 6)
                if row[field] is not None
                else None
            )
        comparison.append(row)
    k = f"{hero.k_ref:.2f}"
    return {
        "disclaimer": NOTICE,
        "mitigation": comparison,
        "interpretation": "A scalar field trigger misses direction and current redistribution. Static maxima are always-armed. Gannon uses the same forcing with different trigger schedules. Thermal values use the generic central 95C case, null where unavailable. Deltas relative to unblocked are not premium credits.",
        "directional": [c for c in cards if c["fleet"] == "Unblocked"],
        "gannon": peak,
        "geology": {
            "peak_utc": geo["peak_utc"],
            "uniform_vkm": geo["uniform_1e4_peak_e_vkm"],
            "quebec_vkm": geo["quebec_1d_peak_e_vkm"],
            "taps": layers["selected_quebec_num_taps"],
            "thresholds": geo["thresholds_by_k_ref"][k],
            "quebec_full": layers["dst0429_same_schedule_quebec_1d"]["full_storm"][k],
        },
    }
