"""Generate docs/RESULTS_TABLES.md and LaTeX fragments under docs/tables/*.tex.

Strictly read-only: every single number is read programmatically from the
SHA-256 verified JSON artifacts on disk (zero hand-typed metrics).
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw"
DEMO = RAW / "demo"
OUT_MD = REPO / "docs" / "RESULTS_TABLES.md"
TEX_DIR = REPO / "docs" / "tables"
TEX_DIR.mkdir(parents=True, exist_ok=True)


def _load(rel_path: str) -> dict:
    return json.loads((RAW / rel_path).read_text(encoding="utf-8"))


def _tex_escape(s: str) -> str:
    return (
        str(s)
        .replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
        .replace("≥", r"$\ge$")
        .replace("≤", r"$\le$")
        .replace("Δ", r"$\Delta$")
        .replace("Θ", r"$\Theta$")
        .replace("×", r"$\times$")
        .replace("°", r"$^\circ$")
        .replace("−", "-")
        .replace("→", r"$\to$")
    )


def _write_tex(filename: str, caption: str, label: str, col_spec: str, headers: list[str], rows: list[list[str]]) -> None:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        " & ".join(_tex_escape(h) for h in headers) + r" \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(" & ".join(_tex_escape(c) for c in r) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])
    (TEX_DIR / filename).write_text("\n".join(lines), encoding="utf-8")


def _md_table(headers: list[str], aligns: list[str], rows: list[list[str]]) -> list[str]:
    def row(cells: list[str]) -> str:
        return "| " + " | ".join(cell.replace("|", r"\|") for cell in cells) + " |"

    out = [
        row(headers),
        "| " + " | ".join(aligns) + " |",
    ]
    for r in rows:
        out.append(row(r))
    return out


def _fmt(v: float | int | None, nd: int = 2, suffix: str = "") -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.{nd}f}{suffix}"
    return f"{v}{suffix}"


def main() -> None:
    cv = _load("cv_lgbm_h30_results.json")
    p3c = _load("phase3c_locked_offsets.json")
    fe = _load("test_frozen_eval.json")
    cf_exact = _load("test_counterfactuals_exact_gridenv.json")
    s5 = _load("demo/summary_nh5.json")
    v120 = _load("test_secondary_v120_eval.json")
    br = _load("test_secondary_v120_bridge.json")
    v120_cf = _load("test_secondary_v120_counterfactuals.json")
    v2 = _load("physics_realism_layered_earth_v2.json")
    geo = _load("geology_threshold.json")
    th = _load("physics_realism_thermal.json")

    md: list[str] = [
        "# Solhelm — Master Results Tables (Auto-Generated)",
        "",
        "> **Provenance:** Generated programmatically by `scripts/generate_results_tables.py` from SHA-256 verified JSON artifacts under `data/raw/`. Zero hand-typed metrics. `v1.1.4` Primary Test and `v1.2.0` Secondary Evaluation are kept strictly **side-by-side** (never merged). Provisional Holdout (`DST0445`–`DST0447`) remains sealed.",
        "",
    ]

    # -----------------------------------------------------------------
    # TABLE 1: Training 5-fold CV (H=30)
    # -----------------------------------------------------------------
    t1_headers = ["Quantile", "LGBM Pinball (All)", "Pers. Pinball (All)", "LGBM Pinball (≥1.0)", "Pers. Pinball (≥1.0)", "LGBM Cov (All)", "LGBM Cov (≥2.086)"]
    t1_rows: list[list[str]] = []
    for qk in ("q50", "q90", "q95"):
        p = cv["pinball"][qk]
        if qk in cv["coverage"]:
            c_all = f"{cv['coverage'][qk]['lgb_overall'] * 100:.2f}%"
            c_tail = f"{cv['coverage'][qk]['lgb_ge_2.086'] * 100:.2f}%"
        else:
            c_all = "—"
            c_tail = "—"
        t1_rows.append([
            qk,
            f"{p['lgb_overall']:.4f}",
            f"{p['pers_overall']:.4f}",
            f"{p['lgb_ge_1.0']:.4f}",
            f"{p['pers_ge_1.0']:.4f}",
            c_all,
            c_tail,
        ])

    md.extend([
        "## Table 1 — Training 5-Fold Group CV (`H=30`, `1998–2002`)",
        "",
        "> **Tables 1 and 2.** Historical folds separate event IDs but do not consistently separate padded windows by 72 hours. See the [split audit](RELEASE_READINESS.md).",
        "",
        f"- **Storms / Rows:** `{cv['n_storms']}` storms, `{cv['n_rows']}` rows (`n_high_act>=1.0 = {cv['n_high_act_ge_1.0']}`, `n_tail>=2.086 = {cv['n_tail_ge_2.086']}`), `{cv['n_splits']}` folds.",
        f"- **Raw quantile crossings before monotonic repair:** `{cv['raw_rows_crossed']}` rows (`{cv['raw_pct_rows_crossed']:.2f}%`).",
        "",
        *_md_table(t1_headers, ["---", "---:", "---:", "---:", "---:", "---:", "---:"], t1_rows),
        "",
    ])
    _write_tex(
        "table1_training_cv.tex",
        f"Training 5-fold group cross-validation (H=30 min, {cv['n_storms']} storms, {cv['n_rows']} rows): LightGBM vs. persistence pinball loss and raw empirical coverage.",
        "tab:training_cv",
        "lrrrrrr",
        t1_headers,
        t1_rows,
    )

    # -----------------------------------------------------------------
    # TABLE 2: Calibration 5-Fold Cross-Calibration & Locked Offsets
    # -----------------------------------------------------------------
    t2_headers = ["Horizon", "Policy", "Marginal %", "R0 Quiet %", "R1 Elevated %", "R2 Storm %", "Tail ≥2.086 %", "n_inf"]
    t2_rows: list[list[str]] = []
    t2_pols = [
        ("Raw q95", "raw_q95"),
        ("Marginal LogCQR q95", "xcal_marginal_q95"),
        ("Mondrian LogCQR q90", "xcal_mondrian_q90"),
        ("Mondrian LogCQR q95", "xcal_mondrian_q95"),
        ("Mondrian+ACI q95 (γ=0.02)", "xcal_aci_q95_g002"),
    ]
    for hk, hlbl in (("h30", "H=30"), ("h60", "H=60")):
        cx = p3c[hk]["coverage_xcal"]
        for plbl, pk in t2_pols:
            d = cx[pk]
            t2_rows.append([
                hlbl, plbl,
                f"{d['marginal_pct']:.2f}%",
                f"{d['R0_Quiet_pct']:.2f}%",
                f"{d['R1_Elevated_pct']:.2f}%",
                f"{d['R2_Storm_pct']:.2f}%",
                f"{d['tail_ge_2086_pct']:.2f}%",
                str(d["n_inf"]),
            ])

    off30 = p3c["h30"]["locked_full40"]["mondrian_q95_s1"]["deltas_log"]
    off60 = p3c["h60"]["locked_full40"]["mondrian_q95_s1"]["deltas_log"]
    md.extend([
        "## Table 2 — Calibration 5-Fold Cross-Calibration (`2003–2016`, `40` PASS Storms) & Locked Offsets",
        "",
        f"- **Locked Mondrian Log-Space CQR `q95` (`stride=1`) offsets:**",
        f"  - `H=30`: `R0 = +{off30['R0_Quiet']:.6f}`, `R1 = +{off30['R1_Elevated']:.6f}`, `R2 = +{off30['R2_Storm']:.6f}` (`n_valid = {p3c['h30']['n_valid_rows']}`, `n_tail = {p3c['h30']['n_tail_ge_2086']}`).",
        f"  - `H=60`: `R0 = +{off60['R0_Quiet']:.6f}`, `R1 = +{off60['R1_Elevated']:.6f}`, `R2 = +{off60['R2_Storm']:.6f}` (`n_valid = {p3c['h60']['n_valid_rows']}`, `n_tail = {p3c['h60']['n_tail_ge_2086']}`).",
        "",
        *_md_table(t2_headers, ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:"], t2_rows),
        "",
    ])
    _write_tex(
        "table2_calibration_xcal.tex",
        f"Calibration 5-fold cross-calibration ({p3c['calibration_storms_pass']} storms, {p3c['calibration_range']}) empirical coverage across regimes and tail (Y >= 2.086 V/km).",
        "tab:calibration_xcal",
        "llrrrrrr",
        t2_headers,
        t2_rows,
    )

    # -----------------------------------------------------------------
    # TABLE 3: Locked v1.1.4 Primary Test Coverage & Scoreboard
    # -----------------------------------------------------------------
    t3c_headers = ["Horizon", "Policy", "Marginal %", "R0 Quiet %", "R1 Elevated %", "R2 Storm %", "Tail ≥2.086 %", "n_inf"]
    t3c_rows: list[list[str]] = []
    t3_pols = [
        ("Raw q90", "raw_q90"),
        ("Raw q95", "raw_q95"),
        ("Marginal LogCQR q95", "marginal_logcqr_q95"),
        ("Mondrian LogCQR q90", "mondrian_logcqr_q90"),
        ("Mondrian LogCQR q95 (PRIM)", "mondrian_logcqr_q95_PRIMARY"),
        ("Mondrian+ACI q95 (γ=0.02)", "mondrian_aci_q95_g002"),
    ]
    for hk, hlbl in (("h30", "H=30"), ("h60", "H=60")):
        cov = fe[hk]["coverage"]
        for plbl, pk in t3_pols:
            d = cov[pk]
            t3c_rows.append([
                hlbl, plbl,
                f"{d['marginal_pct']:.2f}%",
                f"{d['R0_Quiet_pct']:.2f}%",
                f"{d['R1_Elevated_pct']:.2f}%",
                f"{d['R2_Storm_pct']:.2f}%",
                f"{d['tail_ge_2086_pct']:.2f}%",
                str(d["n_inf"]),
            ])

    t3s_headers = ["Tier (V/km)", "Policy", "Miss ep/tot", "Miss min/tot", "FA ep/tot alert", "Duty %"]
    t3s_rows: list[list[str]] = []
    keep_pols = {
        "Do Nothing",
        "Naive |E| >= 0.5x*",
        "Naive q50 >= 0.5x*",
        "Raw LGB q95",
        "Marginal LogCQR q95",
        "Mondrian LogCQR q95 (PRIM)",
        "Mondrian+ACI q95 (g=0.02)",
    }
    for tier in ("2.086", "3.848", "4.300", "5.400", "6.258", "6.900"):
        for r in fe["h30"]["scoreboard"][tier]:
            if r["policy"] in keep_pols:
                t3s_rows.append([
                    tier,
                    r["policy"],
                    f"{r['miss_ep']}/{r['tot_cross_ep']}",
                    f"{r['miss_min']}/{r['tot_cross_min']}",
                    f"{r['fa_ep']}/{r['tot_alert_ep']}",
                    f"{r['duty_pct']:.2f}%",
                ])

    md.extend([
        f"## Table 3 — Locked `v1.1.4` Primary Test (`{fe['n_test_pass']} PASS / {fe['n_test_fail']} FAIL` of `{fe['n_test_events_total']}`)",
        "",
        f"- **First Test download UTC:** `{fe['first_test_download_utc']}` | **H=30 valid rows:** `{fe['h30']['n_valid_rows']}` (`n_tail = {fe['h30']['n_tail_ge_2086']}` across `{fe['h30']['n_tail_storms']}` storms) | **H=60 valid rows:** `{fe['h60']['n_valid_rows']}` (`n_tail = {fe['h60']['n_tail_ge_2086']}`).",
        "",
        "### Table 3a — Coverage",
        "",
        *_md_table(t3c_headers, ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:"], t3c_rows),
        "",
        "### Table 3b — Operational Scoreboard (`H=30`, `D_min = 15 min`)",
        "",
        *_md_table(t3s_headers, ["---:", "---", "---:", "---:", "---:", "---:"], t3s_rows),
        "",
    ])
    _write_tex(
        "table3_primary_test_v114.tex",
        f"Locked v1.1.4 Primary Test ({fe['n_test_pass']} PASS / {fe['n_test_fail']} FAIL) empirical coverage across regimes and tail (Y >= 2.086 V/km).",
        "tab:primary_test_v114",
        "llrrrrrr",
        t3c_headers,
        t3c_rows,
    )

    # -----------------------------------------------------------------
    # TABLE 4: Exact GridEnv Counterfactuals & Closed-Loop _nh5 Ledger
    # -----------------------------------------------------------------
    t4_headers = ["Fleet", "Thr (V/km)", "Policy", "Peak |I_eff|", "≥75A", "V_min (p.u.)", "<0.92", "Sw (old→new)", "Duty %", "FA sw"]
    t4_rows: list[list[str]] = []
    led = s5["ledgers"]
    for fleet, thr in [("K3", "2.086"), ("T2", "2.086"), ("T3", "2.086"), ("T2", "3.848"), ("T3", "3.848"), ("T3", "4.300")]:
        key = f"DST0429_k1.18_split0_{fleet}"
        for pol, plbl in [
            ("do_nothing", "Do Nothing"),
            ("naive_e_05x", "Naive |E| 0.5×"),
            ("marginal_q95", "Marginal q95"),
            ("solhelm_mond95", "Solhelm Mond95"),
        ]:
            d = led[key][thr][pol]
            t4_rows.append([
                fleet, thr, plbl,
                f"{d['peak_ieff_a_phase']:.2f}",
                str(d["min_ge_75a"]),
                f"{d['v_min_pu']:.6f}",
                str(d["min_lt_0.92"]),
                f"{d['switches_old_nh0']}→{d['switches']}",
                f"{d['armed_duty_pct']:.2f}%",
                str(d["fa_switches"]),
            ])

    c118 = cf_exact["combos"]["k1.18_split0"]
    md.extend([
        "## Table 4 — Exact `GridEnv` Counterfactuals & Phase 5A.2 Closed-Loop `_nh5` Ledger (`DST0429`, `k=1.18, split=F`)",
        "",
        f"- **Unblocked `DST0429` (`k=1.18, split=F`):** `E(0.92) = {c118['e_092_vkm']:.1f} V/km`, `V_min = {c118['min_v_min_pu']:.6f} p.u.`, `{c118['total_min_lt_0.92']}` min `< 0.92 p.u.`, `{c118['total_non_converged']}` non-converged steps. Solver: `nr`, `max_iteration=100`, warm-start, `recycle=False`, `nan_hold_min=5`.",
        "",
        *_md_table(t4_headers, ["---", "---:", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"], t4_rows),
        "",
    ])
    _write_tex(
        "table4_closed_loop_nh5.tex",
        "Exact GridEnv DST0429 closed-loop cost ledger (k=1.18, split=F, nan_hold=5 min; old nan_hold=0 switch counts shown before arrow).",
        "tab:closed_loop_nh5",
        "lrlrrrrrrr",
        t4_headers,
        t4_rows,
    )

    # -----------------------------------------------------------------
    # TABLE 5: Pre-Registered v1.2.0 Secondary Eval (Side-by-Side)
    # -----------------------------------------------------------------
    t5_headers = ["Horizon", "Metric", "v1.2.0 Secondary (NCEI)", "v1.1.4 Primary (locked)"]
    t5_rows: list[list[str]] = []
    for hk, hlbl in (("h30", "H=30"), ("h60", "H=60")):
        s_cov = v120[hk]["coverage"]
        p_cov = v120[f"v114_reference_{hk}"]["coverage"]
        t5_rows.extend([
            [hlbl, "Valid rows / storms", f"{v120[hk]['n_valid_rows']} / {v120[hk]['n_storms']}",
             f"{fe[hk]['n_valid_rows']} / {fe[hk]['n_storms']}"],
            [hlbl, "Tail rows (Y ≥ 2.086) / storms", f"{v120[hk]['n_tail_ge_2086']} / {v120[hk]['n_tail_storms']}", f"{v120[f'v114_reference_{hk}']['n_tail_ge_2086']} / {v120[f'v114_reference_{hk}']['n_tail_storms']}"],
            [hlbl, "Mondrian q95 Marginal %", f"{s_cov['mondrian_logcqr_q95_PRIMARY']['marginal_pct']:.2f}%", f"{p_cov['mondrian_logcqr_q95_PRIMARY']['marginal_pct']:.2f}%"],
            [hlbl, "Mondrian q95 R2 Storm %", f"{s_cov['mondrian_logcqr_q95_PRIMARY']['R2_Storm_pct']:.2f}%", f"{p_cov['mondrian_logcqr_q95_PRIMARY']['R2_Storm_pct']:.2f}%"],
            [hlbl, "Mondrian q95 Tail ≥2.086 %", f"{s_cov['mondrian_logcqr_q95_PRIMARY']['tail_ge_2086_pct']:.2f}%", f"{p_cov['mondrian_logcqr_q95_PRIMARY']['tail_ge_2086_pct']:.2f}%"],
            [hlbl, "Marginal LogCQR q95 Tail %", f"{s_cov['marginal_logcqr_q95']['tail_ge_2086_pct']:.2f}%", f"{p_cov['marginal_logcqr_q95']['tail_ge_2086_pct']:.2f}%"],
        ])

    ga = br["groups"]["group_a"]
    gb = br["groups"]["group_b"]
    d32_cf = v120_cf["storms"]["DST0432"]["ledgers"]["3.848"]
    md.extend([
        f"## Table 5 — Pre-Registered `v1.2.0` Secondary Evaluation (`{v120['n_pass']} PASS / {v120['n_fail']} FAIL`, Side-by-Side with `v1.1.4`)",
        "",
        f"- **Prereg commit:** `{v120['prereg_commit_sha'][:7]}` (pushed `{v120['prereg_pushed_utc']}`). **Never merged** with locked `v1.1.4`.",
        f"- **Bridge Check:** Group A (`n={len(ga['storm_ids'])}`) `med Δv_sw = {ga['matched_deltas']['v_sw_kms']['median']:.2f} km/s`, `med ΔBz = {ga['matched_deltas']['bz_gsm']['median']:.3f} nT` (**{ga['verdict']}**); Group B (`n={len(gb['storm_ids'])}`) `med Δv_sw = {gb['matched_deltas']['v_sw_kms']['median']:.2f} km/s`, `med ΔBz = {gb['matched_deltas']['bz_gsm']['median']:.3f} nT` (**{gb['verdict']}**).",
        f"- **DST0432 Tier 1 (`3.848 V/km`, `T3, k=1.18, split=F, nan_hold=5`):** Do Nothing / Marginal `{d32_cf['do_nothing']['peak_ieff_a_phase']:.2f} A/ph` vs. Solhelm `{d32_cf['solhelm_mond95']['peak_ieff_a_phase']:.2f} A/ph` (`{d32_cf['solhelm_mond95']['switches']}` switch, `{d32_cf['solhelm_mond95']['armed_duty_pct']:.2f}%` duty).",
        "",
        *_md_table(t5_headers, ["---", "---", "---:", "---:"], t5_rows),
        "",
    ])
    _write_tex(
        "table5_secondary_v120.tex",
        f"Pre-registered v1.2.0 Secondary Evaluation ({v120['n_pass']} PASS / {v120['n_fail']} FAIL, NCEI DSCOVR) shown side-by-side with locked v1.1.4 Primary Test (never merged).",
        "tab:secondary_v120",
        "llrr",
        t5_headers,
        t5_rows,
    )

    # -----------------------------------------------------------------
    # TABLE 6: Phase 7B.1 Physics Realism (v2 256-tap + Delta Thermal)
    # -----------------------------------------------------------------
    t6_headers = ["Event", "Dst (nT)", "Uniform |E| (V/km)", "Quebec 1D 256-tap (V/km)", "Ratio (Q1D/Unif)", "r(|E|)"]
    t6_rows: list[list[str]] = []
    for ev, c in v2["comparisons_converged_256taps"].items():
        t6_rows.append([
            ev,
            str(c["minimum_dst_nT"]),
            f"{c['uniform_peak_e_vkm']:.3f}",
            f"{c['quebec_1d_peak_e_vkm']:.3f}",
            f"{c['peak_ratio_q1d_over_unif']:.4f}",
            f"{c['pearson_r_mag']:.4f}",
        ])

    t6t_headers = ["Case", "T_base", "Δ Peak Θ_H (°C)", "Saved min ≥140°C", "Δ Excess Aging (hr)"]
    t6t_rows: list[list[str]] = []
    for cname, cdata in th["cases"].items():
        for tb, td in cdata["central_by_t_base_c"].items():
            rel = td["relative_solhelm_minus_do_nothing"]
            t6t_rows.append([
                cname,
                tb,
                f"{rel['delta_peak_theta_h_c']:+.2f}",
                str(rel["saved_min_ge_140c"]),
                f"{rel['delta_excess_lol_hr']:+.4f}",
            ])

    g118 = geo["thresholds_by_k_ref"]["1.18"]
    md.extend([
        "## Table 6 — Phase 7B.1 Physics Realism (256-Tap Quebec 1D & Delta-Only Thermal Sensitivity)",
        "",
        f"- **Headline:** Uniform `1e-4 S/m` sits at `{geo['uniform_1e4_scale_vs_quebec_1d']:.3f}×` NERC Quebec 1D (`{geo['uniform_1e4_peak_e_vkm']:.3f}` vs. `{geo['quebec_1d_peak_e_vkm']:.3f} V/km` on `DST0429`). At `k_ref=1.18, split=F`, thresholds relative to Quebec 1D are `{g118['scale_for_25_A_ph']:.3f}×` (`25 A/ph`), `{g118['scale_for_75_A_ph']:.3f}×` (`75 A/ph`), and `{g118['scale_for_vmin_lt_092']:.3f}×` (`V_min < 0.92 p.u.`).",
        "",
        "### Table 6a — Converged `256`-Tap Quebec 1D vs. Uniform `1e-4 S/m`",
        "",
        *_md_table(t6_headers, ["---", "---:", "---:", "---:", "---:", "---:"], t6_rows),
        "",
        "### Table 6b — Illustrative Thermal Model (Delta Only, Assumed Parameter Sweep)",
        "",
        f"> {th['disclaimer']}",
        "",
        *_md_table(t6t_headers, ["---", "---:", "---:", "---:", "---:"], t6t_rows),
        "",
    ])
    _write_tex(
        "table6_physics_realism_7b1.tex",
        "Phase 7B.1 converged 256-tap NERC TPL-007-4 Quebec 1D earth comparison against uniform 1e-4 S/m half-space.",
        "tab:physics_realism_7b1",
        "lrrrrr",
        t6_headers,
        t6_rows,
    )

    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    tex_files = sorted(TEX_DIR.glob("*.tex"))
    print(f"Wrote {OUT_MD} ({len(md)} lines) and {len(tex_files)} LaTeX tables in {TEX_DIR}")


if __name__ == "__main__":
    main()
