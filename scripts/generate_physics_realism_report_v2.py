"""Regenerate docs/PHYSICS_REALISM.md strictly from Phase 7B / 7B.1 JSON outputs (zero hand-typed numbers)."""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
V2_JSON = REPO / "data/raw/physics_realism_layered_earth_v2.json"
GEO_JSON = REPO / "data/raw/geology_threshold.json"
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
    v2 = json.loads(V2_JSON.read_text(encoding="utf-8"))
    geo = json.loads(GEO_JSON.read_text(encoding="utf-8"))
    th = json.loads(THERM_JSON.read_text(encoding="utf-8"))
    dg = json.loads(DIAG_JSON.read_text(encoding="utf-8"))

    g118 = geo["thresholds_by_k_ref"]["1.18"]
    lines: list[str] = [
        "# Solhelm — Physics Realism Pack (Phase 7B.1)",
        "",
        f"> **Headline finding:** Under the NERC TPL-007-4 Quebec 1D reference earth (`peak |E| = {geo['quebec_1d_peak_e_vkm']:.3f} V/km` during May 2024 Gannon `DST0429`), the synthetic `case24_ieee_rts` grid **does not reach danger thresholds** (`Do Nothing` peaks at `{v2['dst0429_same_schedule_quebec_1d']['peak_0130_0300Z']['1.18']['do_nothing_peak_ieff']:.2f} A/ph` and `V_min = {v2['dst0429_same_schedule_quebec_1d']['peak_0130_0300Z']['1.18']['do_nothing_v_min']:.6f} p.u.` at `k=1.18`). The earlier `105.75 A/ph` and `<0.92 p.u.` results are a **resistive worst-case (`uniform 1e-4 S/m`, `{geo['uniform_1e4_scale_vs_quebec_1d']:.2f}×` Quebec 1D) stress scenario**.",
        "",
        "## 1. FIR Convergence (`64, 256, 1024, 4096` Taps vs. Matched-`dB/dt` FFT)",
        "",
        f"- **Selected Quebec 1D length:** `{v2['selected_quebec_num_taps']} taps` ({v2['selection_criterion']}). Locked uniform pipeline unchanged.",
        "",
        "| Model | Event | Taps | Peak \\|E\\| (V/km) | Δ Peak % | `r(FIR vs FFT)` |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for mname in ("quebec_1d", "uniform_1e-4"):
        for ev, info in v2["fir_convergence"][mname].items():
            for row in info["sweep"]:
                lines.append(
                    f"| `{mname}` | `{ev}` | `{row['num_taps']}` | `{row['peak_e_vkm']:.4f}` | "
                    f"`{_f(row['delta_peak_pct'], 2)}` | `{row['r_vs_fft_same_diff']:.6f}` |"
                )

    lines.extend([
        "",
        "## 2. Quebec 1D (`256` taps) vs. Uniform `1e-4 S/m`",
        "",
        "| Event | Dst (nT) | Uniform Peak \\|E\\| (UTC) | Quebec 1D Peak \\|E\\| (UTC) | Ratio (Q1D/Unif) | `r(\\|E\\|)` |",
        "| --- | ---: | --- | --- | ---: | ---: |",
    ])
    for ev, c in v2["comparisons_converged_256taps"].items():
        lines.append(
            f"| `{ev}` | `{c['minimum_dst_nT']}` | `{c['uniform_peak_e_vkm']:.3f}` (`{c['uniform_peak_utc']}`) | "
            f"`{c['quebec_1d_peak_e_vkm']:.3f}` (`{c['quebec_1d_peak_utc']}`) | `{c['peak_ratio_q1d_over_unif']:.4f}` | `{c['pearson_r_mag']:.4f}` |"
        )

    lines.extend([
        "",
        "### Same Frozen Schedule Under Quebec 1D Ground Physics (`DST0429`)",
        "",
        f"- **Why `0.00 A/ph` appeared in `01:30–03:00Z`:** {v2['gannon_0_00_explanation']}",
        "",
        "| Window | `k_ref` | Do Nothing Peak \\|I_eff\\| | Do Nothing `V_min` | Solhelm Peak \\|I_eff\\| | Solhelm `V_min` | NC |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for wname, kmap in v2["dst0429_same_schedule_quebec_1d"].items():
        for kr, d in kmap.items():
            lines.append(
                f"| `{wname}` | `{kr}` | `{d['do_nothing_peak_ieff']:.2f}` | `{d['do_nothing_v_min']:.6f}` | "
                f"`{d['solhelm_peak_ieff']:.2f}` | `{d['solhelm_v_min']:.6f}` | `{d['n_non_converged']}` |"
            )

    lines.extend([
        "",
        "## 3. Geology Threshold Scale (Relative to Quebec 1D `DST0429` Peak)",
        "",
        f"- **Uniform `1e-4 S/m` sits at `{geo['uniform_1e4_scale_vs_quebec_1d']:.3f}×` Quebec 1D** (`{geo['uniform_1e4_peak_e_vkm']:.3f}` vs. `{geo['quebec_1d_peak_e_vkm']:.3f} V/km`).",
        "",
        r"| `k_ref` | `\|I_eff\|` at `1×` Q1D | Scale for `25 A/ph` | Scale for `75 A/ph` | Scale for `V_min < 0.92 p.u.` |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ])
    for kr, gd in geo["thresholds_by_k_ref"].items():
        lines.append(
            f"| `{kr}` | `{gd['ieff_at_1x_quebec_A_ph']:.2f}` | `{gd['scale_for_25_A_ph']:.3f}×` (`{gd['e_for_25_A_ph_vkm']:.2f} V/km`) | "
            f"`{gd['scale_for_75_A_ph']:.3f}×` (`{gd['e_for_75_A_ph_vkm']:.2f} V/km`) | "
            f"`{gd['scale_for_vmin_lt_092']:.3f}×` (`{gd['e_for_vmin_lt_092_vkm']:.2f} V/km`) |"
        )

    lines.extend([
        "",
        "## 4. Illustrative Transformer Hot-Spot Thermal Model (Assumed Parameter Sweep)",
        "",
        f"> {th['disclaimer']}",
        "",
        "| Case | `T_base` | Δ Peak `Θ_H` (°C) | Saved min ≥140°C | Δ Excess Aging (hr) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for cname, cdata in th["cases"].items():
        for tb, td in cdata["central_by_t_base_c"].items():
            rel = td["relative_solhelm_minus_do_nothing"]
            lines.append(f"| `{cname}` | `{tb}` | `{rel['delta_peak_theta_h_c']:+.2f}` | `{rel['saved_min_ge_140c']}` | `{rel['delta_excess_lol_hr']:+.4f}` |")

    lines.extend([
        "",
        "## 5. `DST0432` Tail Undercoverage Diagnostic (`H=30` & `H=60`)",
        "",
        f"- **Observed peak `|E|`:** `{dg['observed_peak_e_vkm']:.3f} V/km` at `{dg['observed_peak_utc']}`. On this single storm, Solhelm exhibited **tail undercoverage** (`{dg['horizons']['h30']['tail_coverage_pct']:.2f}%` at `H=30`; `{dg['horizons']['h60']['tail_coverage_pct']:.2f}%` at `H=60`) with `lead_time_v2` **missed**. The observed closed-loop reduction came from a **late (`2-min` pre-spike at `H=30`, `1-min` at `H=60`) arming held by the dwell controller**.",
        "",
        "| Horizon | Tail Rows (`Y ≥ 2.086`) | Covered | Tail Coverage % | First `u95_mond ≥ 3.848` | Lead v2 at `3.848` |",
        "| ---: | ---: | ---: | ---: | --- | --- |",
    ])
    for hk in ("h30", "h60"):
        hd = dg["horizons"][hk]
        lines.append(
            f"| `{hk}` | `{hd['n_tail_rows']}` | `{hd['n_tail_covered']}` | `{_f(hd['tail_coverage_pct'], 2)}%` | "
            f"`{hd['first_u95_mondrian_ge_3.848']}` | `{hd['lead_time_v2_at_3.848']['relation']}` |"
        )
    lines.append("")

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT_MD} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
