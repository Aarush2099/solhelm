"""Programmatically generate docs/SECONDARY_EVAL_v1.2.0.md from JSON outputs (zero hand-typed numbers)."""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MANIFEST_NCEI = REPO / "data/raw/ncei/MANIFEST_ncei.json"
BRIDGE_JSON = REPO / "data/raw/test_secondary_v120_bridge.json"
EVAL_JSON = REPO / "data/raw/test_secondary_v120_eval.json"
CF_JSON = REPO / "data/raw/test_secondary_v120_counterfactuals.json"
OUT_MD = REPO / "docs/SECONDARY_EVAL_v1.2.0.md"


def _fmt(v, nd=2):
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def main() -> None:
    man_n = json.loads(MANIFEST_NCEI.read_text(encoding="utf-8"))
    br = json.loads(BRIDGE_JSON.read_text(encoding="utf-8"))
    ev = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
    cf = json.loads(CF_JSON.read_text(encoding="utf-8"))

    # Compute first post-prereg NCEI download timestamp
    all_post = man_n["bridge_files"] + man_n["secondary_files"]
    first_dl = min(x["downloaded_at_utc"] for x in all_post) if all_post else "n/a"

    lines: list[str] = [
        "# Solhelm — Secondary Evaluation Report (v1.2.0)",
        "",
        "> **Scope:** Secondary Evaluation on operational NOAA NCEI DSCOVR (`f1m`/`m1m`) telemetry. **Never replaces or merges into** locked `v1.1.4` Primary Test numbers.",
        "",
        "## 1. Pre-Registration & Provenance",
        "",
        f"- **Pre-registration commit:** `{ev['prereg_commit_sha']}`",
        f"- **Official GitHub push UTC:** `{ev['prereg_pushed_utc']}`",
        f"- **OpenTimestamps proof:** `docs/PREREG_v1.2.0.md.ots`",
        f"- **First post-prereg NCEI download UTC:** `{first_dl}`",
        f"- **Archive base URL:** `{man_n['ncei_base_url']}`",
        f"- **Verified timestamp shift:** `+1 min` causal shift (NCEI left-edge `[t, t+60s)` → Solhelm right-edge `(t-60s, t]`; proven on `DST0416` `2016-10-13` `m1m` vs `cal_1min`).",
        f"- **Step 0 Calibration-only schema files excluded from post-prereg check by name:** "
        + ", ".join(f"`{x['file_name']}`" for x in man_n["schema_check_files"]),
        f"- **NCEI missing daily files (outages/unarchived):** `{len(man_n.get('missing_daily_products', []))}`",
        "",
        "## 2. Two-Part Bridge Check (Diagnostic Only)",
        "",
        "| Group | Storms | med Δv_sw (km/s) | IQR Δv_sw | med ΔBz (nT) | IQR ΔBz | Δmarg q95 (pp) | Δtail q95 (pp) | Verdict |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]

    for gkey, glabel in (("group_a", "Group A (DSCOVR vs DSCOVR)"), ("group_b", "Group B (ACE/Wind plasma vs NCEI)")):
        g = br["groups"][gkey]
        md = g["matched_deltas"]
        lines.append(
            f"| {glabel} | `{len(g['storm_ids'])}` | `{_fmt(md['v_sw_kms']['median'], 2)}` | "
            f"`{_fmt(md['v_sw_kms']['iqr'], 2)}` | `{_fmt(md['bz_gsm']['median'], 3)}` | "
            f"`{_fmt(md['bz_gsm']['iqr'], 3)}` | `{_fmt(g['delta_marg_q95_cov_pp_h30'], 2)}` | "
            f"`{_fmt(g['delta_tail_q95_cov_pp_h30'], 2)}` | **{g['verdict']}** |"
        )

    lines.extend(["", "Flags per group:"])
    for gkey in ("group_a", "group_b"):
        g = br["groups"][gkey]
        fl = "; ".join(g["material_shift_flags"]) if g["material_shift_flags"] else "none"
        lines.append(f"- **{gkey}:** {fl}")

    # Gannon v2 lead time comparison
    lt_cmp = br["groups"]["group_b"].get("dst0429_lead_time_v2_comparison", {})
    if lt_cmp:
        lines.extend([
            "",
            "### DST0429 (May 2024 Gannon) Lead Time v2 — v1.1.4 vs NCEI Bridge",
            "",
            "| Threshold (V/km) | v1.1.4 lead (min) | NCEI lead (min) | NCEI relation |",
            "| ---: | ---: | ---: | --- |",
        ])
        for lv in lt_cmp.values():
            lines.append(f"| `{lv['threshold_vkm']:.3f}` | `{_fmt(lv['v114_lead_min'], 1)}` | `{_fmt(lv['ncei_lead_min'], 1)}` | `{lv['ncei_relation']}` |")

    lines.extend([
        "",
        "## 3. Secondary Storm Completeness Table (`DST0431`–`DST0444`)",
        "",
        f"**Total:** `{ev['n_pass']} PASS` / `{ev['n_fail']} FAIL` out of `{ev['n_events_total']}` events.",
        "",
        r"| Event | Onset UTC | Dst (nT) | Peak \|E\| (V/km) | Bz % | Vsw % | Np % | OTT % | Status | Reason |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ])
    for r in ev["completeness_table"]:
        st = "PASS" if r["pass"] else "FAIL"
        rs = r["fail_reason"] or "—"
        lines.append(
            f"| `{r['event_id']}` | `{r['onset_utc']}` | `{r['minimum_dst_nT']}` | `{_fmt(r['peak_e_vkm'], 3)}` | "
            f"`{r['bz_valid_pct']:.2f}` | `{r['v_sw_valid_pct']:.2f}` | `{r['np_valid_pct']:.2f}` | "
            f"`{r['ott_valid_pct']:.2f}` | **{st}** | {rs} |"
        )

    lines.extend([
        "",
        "## 4. Coverage Comparison: v1.2.0 Secondary vs Locked v1.1.4 Primary (Side-by-Side, Never Merged)",
        "",
        "| Horizon | Metric | v1.2.0 Secondary (NCEI) | v1.1.4 Primary (locked) |",
        "| ---: | --- | ---: | ---: |",
    ])
    for h in (30, 60):
        hk = f"h{h}"
        vref = ev[f"v114_reference_{hk}"]["coverage"]["mondrian_logcqr_q95_PRIMARY"]
        if hk in ev:
            sc = ev[hk]
            prim = sc["coverage"]["mondrian_logcqr_q95_PRIMARY"]
            lines.append(f"| H={h} | Valid rows / storms | `{sc['n_valid_rows']}` / `{sc['n_storms']}` | — |")
            lines.append(f"| H={h} | Tail rows (`Y >= 2.086`) / storms | `{sc['n_tail_ge_2086']}` / `{sc['n_tail_storms']}` | `{ev[f'v114_reference_{hk}']['n_tail_ge_2086']}` / `{ev[f'v114_reference_{hk}']['n_tail_storms']}` |")
            lines.append(f"| H={h} | Mondrian q95 Marginal % | `{prim['marginal_pct']:.2f}%` | `{vref['marginal_pct']:.2f}%` |")
            lines.append(f"| H={h} | Mondrian q95 R0_Quiet % | `{_fmt(prim['R0_Quiet_pct'], 2)}%` | `{_fmt(vref['R0_Quiet_pct'], 2)}%` |")
            lines.append(f"| H={h} | Mondrian q95 R1_Elevated % | `{_fmt(prim['R1_Elevated_pct'], 2)}%` | `{_fmt(vref['R1_Elevated_pct'], 2)}%` |")
            lines.append(f"| H={h} | Mondrian q95 R2_Storm % | `{_fmt(prim['R2_Storm_pct'], 2)}%` | `{_fmt(vref['R2_Storm_pct'], 2)}%` |")
            lines.append(f"| H={h} | Mondrian q95 Tail (`Y >= 2.086`) % | `{_fmt(prim['tail_ge_2086_pct'], 2)}%` | `{_fmt(vref['tail_ge_2086_pct'], 2)}%` |")
            marg = sc["coverage"]["marginal_logcqr_q95"]
            mref = ev[f"v114_reference_{hk}"]["coverage"]["marginal_logcqr_q95"]
            lines.append(f"| H={h} | Marginal LogCQR q95 Tail % (ablation) | `{_fmt(marg['tail_ge_2086_pct'], 2)}%` | `{_fmt(mref['tail_ge_2086_pct'], 2)}%` |")

    if "h30" in ev:
        lines.extend([
            "",
            "### H=30 Scoreboard (`v1.2.0` Secondary, Tier 0 `2.086 V/km`)",
            "",
            "| Policy | Miss ep / tot | Miss min / tot | FA ep / tot alert | Duty % |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        for row in ev["h30"]["scoreboard"]["2.086"]:
            policy = row["policy"].replace("|", r"\|")
            lines.append(
                f"| {policy} | `{row['miss_ep']}/{row['tot_cross_ep']}` | "
                f"`{row['miss_min']}/{row['tot_cross_min']}` | `{row['fa_ep']}/{row['tot_alert_ep']}` | `{row['duty_pct']:.2f}%` |"
            )

    # Spotlight DST0436 (Oct 2024)
    sp = ev["spotlight_dst0436"]
    spc = sp["completeness"]
    lines.extend([
        "",
        "## 5. Spotlight: `DST0436` (Oct 2024)",
        "",
        rf"- **Catalog Dst min:** `{spc['minimum_dst_nT']} nT` | **Onset:** `{spc['onset_utc']}` | **Peak \|E\|:** `{_fmt(spc['peak_e_vkm'], 3)} V/km`",
        f"- **Completeness:** `Bz = {spc['bz_valid_pct']:.2f}%`, `Vsw = {spc['v_sw_valid_pct']:.2f}%`, `Np = {spc['np_valid_pct']:.2f}%`, `OTT = {spc['ott_valid_pct']:.2f}%` → **{'PASS' if spc['pass'] else 'FAIL'}**"
        + (f" (`{spc['fail_reason']}`)" if spc["fail_reason"] else ""),
    ])
    if sp.get("diagnostics_h30") and sp["diagnostics_h30"].get("lead_times_v2"):
        lines.extend([
            "",
            "| Threshold (V/km) | Crossing UTC | Solhelm lead v2 (min) | Relation |",
            "| ---: | --- | ---: | --- |",
        ])
        for tk, lv in sp["diagnostics_h30"]["lead_times_v2"].items():
            lines.append(f"| `{tk}` | `{lv['t_cross_utc']}` | `{_fmt(lv['lead_min'], 1)}` | `{lv['relation']}` |")

    if sp.get("counterfactual_ledgers"):
        lines.extend([
            "",
            "### `DST0436` Exact `GridEnv` Closed-Loop Ledger (`k=1.18, split=F, T3, nan_hold=5`)",
            "",
            r"| Threshold | Policy | Peak \|I_eff\| | `≥75` | `≥25` | `V_min` | `<0.92` | Switches | FA sw | Duty % |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for tk, pmap in sp["counterfactual_ledgers"].items():
            for pk, d in pmap.items():
                lines.append(
                    f"| `{tk}` | `{pk}` | `{_fmt(d['peak_ieff_a_phase'], 2)}` | `{d['min_ge_75a']}` | "
                    f"`{d['min_ge_25a']}` | `{_fmt(d['v_min_pu'], 6)}` | `{d['min_lt_0.92']}` | "
                    f"`{d['switches']}` | `{d['fa_switches']}` | `{d['armed_duty_pct']:.2f}%` |"
                )

    # All other counterfactual storms
    other_cf = [k for k in sorted(cf.get("storms", {})) if k != "DST0436"]
    if other_cf:
        lines.extend(["", "## 6. Additional Tier-0 Closed-Loop Counterfactuals (`k=1.18, split=F, T3, nan_hold=5`)", ""])
        for sid in other_cf:
            st_info = cf["storms"][sid]
            lines.append(f"### `{sid}` (`max_cond={st_info['max_cond']}`, `NC={st_info['n_non_converged']}`)")
            lines.append("")
            lines.append(r"| Threshold | Policy | Peak \|I_eff\| | `≥75` | `V_min` | `<0.92` | Switches | Duty % |")
            lines.append("| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
            for tk, pmap in st_info["ledgers"].items():
                for pk, d in pmap.items():
                    lines.append(
                        f"| `{tk}` | `{pk}` | `{_fmt(d['peak_ieff_a_phase'], 2)}` | `{d['min_ge_75a']}` | "
                        f"`{_fmt(d['v_min_pu'], 6)}` | `{d['min_lt_0.92']}` | `{d['switches']}` | `{d['armed_duty_pct']:.2f}%` |"
                    )
            lines.append("")

    # Holdout existence check
    hc = man_n.get("holdout_existence_check", {})
    lines.extend([
        "",
        "## 7. Provisional Holdout File-Existence Check (Metadata Only — Zero Content Downloaded)",
        "",
        f"Checked at `{hc.get('checked_at_utc', 'n/a')}` via `{hc.get('method', 'n/a')}`.",
        "",
        "| Event | Window Days | DSCOVR `f1m` | DSCOVR `m1m` | SOLAR-1 `SWIPS` | SOLAR-1 `MAG` |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for hid, info in sorted(hc.get("events", {}).items()):
        lines.append(
            f"| `{hid}` | `{info['dscovr_days_total']}` | `{info['dscovr_f1m_days_present']}/{info['dscovr_days_total']}` | "
            f"`{info['dscovr_m1m_days_present']}/{info['dscovr_days_total']}` | "
            f"`{info['solar1_swips_days_present']}/{info['dscovr_days_total']}` | "
            f"`{info['solar1_mag_days_present']}/{info['dscovr_days_total']}` |"
        )

    lines.extend([
        "",
        "## 8. Limitations",
        "",
        "Operational NOAA NCEI DSCOVR `f1m`/`m1m` files differ from CDAWeb science-quality L1 products (including different processing revisions and real-time operational flags). "
        "This Secondary Evaluation does not replace or merge into the locked `v1.1.4` Primary Test results. "
        "Grid counterfactuals use the synthetic `case24_ieee_rts` test network with fixed `k_ref` and split assumptions; they represent a what-if analysis in this synthetic test grid, not utility operational claims. "
        "Provisional Holdout events (`DST0445`–`DST0447`) remain sealed with zero file contents downloaded.",
        "",
    ])

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT_MD} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
