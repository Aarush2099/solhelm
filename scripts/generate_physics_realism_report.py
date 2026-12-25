"""Programmatically generate docs/PHYSICS_REALISM.md from Phase 7B JSON outputs (zero hand-typed numbers)."""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EARTH_JSON = REPO / "data/raw/physics_realism_layered_earth.json"
THERM_JSON = REPO / "data/raw/physics_realism_thermal.json"
DIAG_JSON = REPO / "data/raw/dst0432_tail_diagnostic.json"
OUT_MD = REPO / "docs/PHYSICS_REALISM.md"


def _f(v, nd=2):
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def main() -> None:
    ea = json.loads(EARTH_JSON.read_text(encoding="utf-8"))
    th = json.loads(THERM_JSON.read_text(encoding="utf-8"))
    dg = json.loads(DIAG_JSON.read_text(encoding="utf-8"))

    lines: list[str] = [
        "# Solhelm — Physics Realism Pack (Phase 7B)",
        "",
        "> **Caveats:** All grid counterfactuals run on the synthetic `case24_ieee_rts` test network. "
        "The hot-spot thermal model is an **illustrative generic LPT parameterization using an assumed parameter sweep** "
        "(not proprietary OEM curves or site-specific utility warranties). "
        "Layered-earth checks apply the **same frozen uniform-earth switching schedule under different ground physics**; "
        "forecasts and thresholds are never re-thresholded with layered-earth `|E|`.",
        "",
        "## 1. 1D Layered Quebec Earth Sensitivity (Wait Recursion)",
        "",
        f"- **Source model:** {ea['earth_model']} (Fernberg 2012 / NERC TPL-007-4).",
        f"- **Uniform `10,000 ohm-m` reduction max relative error:** `{ea['uniform_reduction_max_rel_error']:.3e}`.",
        "",
        "| Event | Dst (nT) | Uniform Peak \\|E\\| (UTC) | Quebec 1D Peak \\|E\\| (UTC) | Ratio (Q1D/Unif) | Pearson r(\\|E\\|) | r(E_N) | r(E_E) | r(FIR vs FFT) |",
        "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for ev, c in ea["comparisons"].items():
        lines.append(
            f"| `{ev}` | `{c['minimum_dst_nT']}` | `{c['uniform_peak_e_vkm']:.3f}` (`{c['uniform_peak_utc']}`) | "
            f"`{c['quebec_1d_peak_e_vkm']:.3f}` (`{c['quebec_1d_peak_utc']}`) | "
            f"`{_f(c['peak_ratio_quebec_over_uniform'], 4)}` | `{c['pearson_r_mag']:.4f}` | "
            f"`{c['pearson_r_en']:.4f}` | `{c['pearson_r_ee']:.4f}` | `{c['fir_vs_fft_pearson_r_mag']:.4f}` |"
        )

    lines.extend([
        "",
        "### Same Frozen Switching Schedule Under Quebec 1D Ground Physics (`peak |I_eff|` and `V_min`)",
        "",
        "| Event | `k_ref` | Schedule | Do Nothing Peak \\|I_eff\\| | Do Nothing `V_min` | Solhelm Peak \\|I_eff\\| | Solhelm `V_min` | NC |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for ev, info in ea["closed_loop_same_schedule_quebec_1d"].items():
        for kr, kd in info["by_k_ref"].items():
            dn = kd["do_nothing"]
            so = kd["solhelm_same_schedule"]
            lines.append(
                f"| `{ev}` | `{kr}` | {info['schedule']} | `{dn['peak_ieff_a_phase']:.2f}` | `{dn['v_min_pu']:.6f}` | "
                f"`{so['peak_ieff_a_phase']:.2f}` | `{so['v_min_pu']:.6f}` | `{kd['n_non_converged']}` |"
            )

    lines.extend([
        "",
        "## 2. Illustrative Transformer Hot-Spot Thermal & Aging Model (Assumed Parameter Sweep)",
        "",
        f"> {th['disclaimer']}",
        "",
        "### Relative Results First: Solhelm vs Do Nothing (Central `slope=0.75 °C/(A/ph)`, `tau=5.0 min`)",
        "",
        "| Case | `T_base` | Δ Peak `Θ_H` (°C) | Saved min ≥140°C | Saved min ≥180°C | Saved min ≥200°C | Δ Excess Aging (hr) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for cname, cdata in th["cases"].items():
        for tb, td in cdata["central_by_t_base_c"].items():
            rel = td["relative_solhelm_minus_do_nothing"]
            lines.append(
                f"| `{cname}` | `{tb}` | `{rel['delta_peak_theta_h_c']:+.2f}` | `{rel['saved_min_ge_140c']}` | "
                f"`{rel['saved_min_ge_180c']}` | `{rel['saved_min_ge_200c']}` | `{rel['delta_excess_lol_hr']:+.4f}` |"
            )

    lines.extend([
        "",
        "### Absolute Policy Results Under Assumption (`slope=0.75 °C/(A/ph)`, `tau=5.0 min`, `T_base=95 °C`)",
        "",
        "| Case | Policy | Peak `Θ_H` (°C) | min ≥140°C | min ≥180°C | min ≥200°C | EqLoL (hr) | Excess Aging (hr) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for cname, cdata in th["cases"].items():
        for pk, d in cdata["central_by_t_base_c"]["95C"]["policies"].items():
            lines.append(
                f"| `{cname}` | `{pk}` | `{d['peak_theta_h_c']:.2f}` | `{d['min_ge_140c']}` | "
                f"`{d['min_ge_180c']}` | `{d['min_ge_200c']}` | `{d['eq_loss_of_life_hr']:.4f}` | `{d['excess_loss_of_life_hr']:.4f}` |"
            )

    lines.extend([
        "",
        "## 3. Read-Only Diagnostic: `DST0432` Tail Undercoverage (`H=30` & `H=60`)",
        "",
        f"- **Observed peak `|E|`:** `{dg['observed_peak_e_vkm']:.3f} V/km` at `{dg['observed_peak_utc']}`.",
        "",
        "| Horizon | Tail Rows (`Y ≥ 2.086`) | Covered | Tail Coverage % | First `u95_mond ≥ 2.086` | First `u95_mond ≥ 3.848` | Lead v2 at `2.086` (min) | Lead v2 at `3.848` (min) | Relation at `3.848` |",
        "| ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | --- |",
    ])
    for hk in ("h30", "h60"):
        hd = dg["horizons"][hk]
        lines.append(
            f"| `{hk}` | `{hd['n_tail_rows']}` | `{hd['n_tail_covered']}` | `{_f(hd['tail_coverage_pct'], 2)}%` | "
            f"`{hd['first_u95_mondrian_ge_2.086']}` | `{hd['first_u95_mondrian_ge_3.848']}` | "
            f"`{_f(hd['lead_time_v2_at_2.086']['lead_min'], 1)}` | `{_f(hd['lead_time_v2_at_3.848']['lead_min'], 1)}` | "
            f"`{hd['lead_time_v2_at_3.848']['relation']}` |"
        )

    lines.append("")
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT_MD} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
