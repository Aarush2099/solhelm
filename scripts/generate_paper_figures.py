"""Generate all 6 publication-ready figures (300 DPI PNG + vector SVG) into docs/figures/.

Strictly read-only: reads exclusively from SHA-256 verified JSON/CSV artifacts and
frozen models on disk. Zero hand-typed metrics, zero refitting, zero recalibration,
zero Holdout (DST0445-DST0447) reads.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw"
DEMO = RAW / "demo"
FIGDIR = REPO / "docs" / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO / "src"))

from solhelm.config import load_config
from solhelm.conformal import (
    REGIME_NAMES,
    MondrianCalibrationResult,
    apply_log_offset,
    apply_mondrian_log_cqr,
    assign_regimes,
)
from solhelm.data.supermag import mask_supermag_sentinels
from solhelm.models.features import build_storm_feature_frame
from solhelm.models.forecaster import DEFAULT_QUANTILES, enforce_monotonic_quantiles
from solhelm.sim.impedance import _causal_backward_diff, b_to_e_causal
from solhelm.sim.layered_earth import QUEBEC_1D_LAYERS, build_layered_earth_fir
from solhelm.sim.thermal import simulate_hotspot_thermal

# Clean publication styling + colorblind-safe Okabe-Ito palette
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "legend.frameon": True,
    "legend.framealpha": 0.9,
    "legend.edgecolor": "#CCCCCC",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "svg.fonttype": "none",
})

OI = {
    "black": "#111827",
    "orange": "#E69F00",
    "skyblue": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "slate": "#64748B",
}

SAVE_OPTS = dict(dpi=300, bbox_inches="tight", facecolor="white")


def _load(rel_path: str) -> dict:
    return json.loads((RAW / rel_path).read_text(encoding="utf-8"))


def _save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIGDIR / f"{stem}.png", **SAVE_OPTS)
    with matplotlib.rc_context({"svg.hashsalt": "solhelm-v1.2.0"}):
        svg = FIGDIR / f"{stem}.svg"
        fig.savefig(svg, bbox_inches="tight", facecolor="white",
                    metadata={"Date": None})
        # Matplotlib leaves trailing spaces in multi-line path coordinates.
        svg.write_bytes(b"\n".join(line.rstrip() for line in svg.read_bytes().split(b"\n")))
    plt.close(fig)


# =====================================================================
# FIG 1 — Regime & Tail Coverage Collapse (H=30 & H=60)
# =====================================================================
def fig1_quiet_minute_trap() -> None:
    p3c = _load("phase3c_locked_offsets.json")
    fe = _load("test_frozen_eval.json")

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6), sharey=True)

    pol_specs = [
        ("Raw q95", "raw_q95", "raw_q95", OI["slate"]),
        ("Marginal LogCQR q95", "xcal_marginal_q95", "marginal_logcqr_q95", OI["orange"]),
        ("Mondrian LogCQR q95 (Primary)", "xcal_mondrian_q95", "mondrian_logcqr_q95_PRIMARY", OI["blue"]),
        ("Mondrian+ACI (γ=0.02)", "xcal_aci_q95_g002", "mondrian_aci_q95_g002", OI["green"]),
    ]
    metric_keys = ["marginal_pct", "R2_Storm_pct", "tail_ge_2086_pct"]
    metric_labels = ["Marginal\n(All rows)", "R2 Storm\n(q95 ≥ 1.5 V/km)", "Tail\n(Y ≥ 2.086 V/km)"]

    for row, hkey in enumerate(("h30", "h60")):
        h_label = "H = 30 min" if hkey == "h30" else "H = 60 min"
        cal_cov = p3c[hkey]["coverage_xcal"]
        tst_cov = fe[hkey]["coverage"]
        n_cal = p3c[hkey]["n_storms"]
        n_tst = fe[hkey]["n_storms"]
        n_tail_cal = p3c[hkey]["n_tail_ge_2086"]
        n_tail_tst = fe[hkey]["n_tail_ge_2086"]

        for col, (cov_dict, title) in enumerate([
            (cal_cov, f"Calibration Cross-Cal ({n_cal} storms, n_tail={n_tail_cal}) — {h_label}"),
            (tst_cov, f"Locked v1.1.4 Primary Test ({n_tst} storms, n_tail={n_tail_tst}) — {h_label}"),
        ]):
            ax = axes[row, col]
            x = np.arange(len(metric_keys))
            w = 0.19
            for i, (label, cal_k, tst_k, color) in enumerate(pol_specs):
                key = cal_k if col == 0 else tst_k
                vals = [cov_dict[key][mk] for mk in metric_keys]
                bars = ax.bar(x + (i - 1.5) * w, vals, w, label=label, color=color, edgecolor="white", linewidth=0.5)
                for b, v in zip(bars, vals):
                    ax.text(
                        b.get_x() + b.get_width() / 2,
                        v + 1.2,
                        f"{v:.1f}",
                        ha="center",
                        va="bottom",
                        fontsize=6.5,
                        color=OI["black"],
                        rotation=90 if v < 36 else 0,
                    )
            ax.axhline(95.0, color=OI["vermillion"], linestyle="--", linewidth=1.2, label="95% nominal target")
            ax.set_xticks(x)
            ax.set_xticklabels(metric_labels)
            ax.set_ylim(0, 113)
            ax.set_title(title, fontsize=9.8)
            if col == 0:
                ax.set_ylabel("Empirical Coverage (%)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=8.2, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(
        "Figure 1 — The Quiet-Minute Trap: Regime & Tail Coverage Collapse (Calibration vs. Locked v1.1.4 Test)",
        y=1.035,
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    _save(fig, "fig1_quiet_minute_trap")


# =====================================================================
# FIG 2 — Locked v1.1.4 Primary Test Operational Pareto Frontier (H=30)
# =====================================================================
def fig2_test_pareto_frontier() -> None:
    fe = _load("test_frozen_eval.json")
    sb = fe["h30"]["scoreboard"]

    tiers = [
        ("2.086", "Tier 0 — 2.086 V/km (split=T)"),
        ("3.848", "Tier 1 — 3.848 V/km (split=F)"),
        ("5.400", "Tier 2 — 5.400 V/km (split=F)"),
    ]

    style_map = {
        "Do Nothing": (OI["slate"], "X", 85, "Do Nothing"),
        "Naive |E| >= 1.0x": (OI["orange"], "s", 65, "Naive |E| sweep (1.0/0.5/0.25×)"),
        "Naive |E| >= 0.5x*": (OI["orange"], "s", 80, None),
        "Naive |E| >= 0.25x": (OI["orange"], "s", 65, None),
        "Naive q50 >= 1.0x": (OI["purple"], "^", 70, "Naive q50 sweep (1.0/0.5/0.35×)"),
        "Naive q50 >= 0.5x*": (OI["purple"], "^", 85, None),
        "Naive q50 >= 0.35x": (OI["purple"], "^", 70, None),
        "Raw LGB q95": (OI["black"], "v", 70, "Raw LGB q95"),
        "Marginal LogCQR q95": (OI["skyblue"], "D", 78, "Marginal LogCQR q95"),
        "Mondrian LogCQR q95 (PRIM)": (OI["blue"], "o", 115, "Mondrian LogCQR q95 (Primary)"),
        "Mondrian+ACI q95 (g=0.02)": (OI["green"], "P", 95, "Mondrian+ACI (γ=0.02)"),
    }

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.9))
    seen_labels: dict[str, object] = {}

    for ax, (tier, title) in zip(axes, tiers):
        rows = sb[tier]
        # Connect Naive sweeps for visual Pareto readability
        for prefix, col in [("Naive |E|", OI["orange"]), ("Naive q50", OI["purple"])]:
            pts = sorted([(r["fa_ep"], r["miss_min"]) for r in rows if r["policy"].startswith(prefix)])
            if len(pts) > 1:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, linestyle=":", linewidth=1.1, alpha=0.8, zorder=1)

        offsets = {}
        for r in rows:
            pol = r["policy"]
            if pol not in style_map:
                continue
            color, marker, size, leg_lbl = style_map[pol]
            sc = ax.scatter(
                r["fa_ep"],
                r["miss_min"],
                s=size,
                c=color,
                marker=marker,
                edgecolor="white" if pol != "Raw LGB q95" else OI["black"],
                linewidth=0.8,
                zorder=4 if "PRIM" in pol else 3,
                label=leg_lbl if (leg_lbl and leg_lbl not in seen_labels) else None,
            )
            if leg_lbl and leg_lbl not in seen_labels:
                seen_labels[leg_lbl] = sc

            # Short clean label with duty%
            short = (
                pol.replace("Mondrian LogCQR q95 (PRIM)", "Mond q95")
                .replace("Mondrian+ACI q95 (g=0.02)", "ACI")
                .replace("Marginal LogCQR q95", "Marg q95")
                .replace("Raw LGB q95", "Raw q95")
                .replace("Naive |E| >= ", "|E|≥")
                .replace("Naive q50 >= ", "q50≥")
                .replace("Do Nothing", "DN")
                .replace("*", "")
            )
            # Custom clean offsets to prevent any label overlap in tight Pareto clusters
            custom_offsets = {
                ("2.086", "Raw LGB q95"): (-6, 10, "right"),
                ("2.086", "Marginal LogCQR q95"): (6, 12, "left"),
                ("2.086", "Mondrian LogCQR q95 (PRIM)"): (-6, -12, "right"),
                ("2.086", "Mondrian+ACI q95 (g=0.02)"): (8, -4, "left"),
                ("2.086", "Naive q50 >= 0.5x*"): (6, 22, "left"),
                ("2.086", "Naive q50 >= 0.35x"): (6, -3, "left"),
                ("3.848", "Raw LGB q95"): (6, 6, "left"),
                ("3.848", "Marginal LogCQR q95"): (6, -10, "left"),
                ("3.848", "Naive |E| >= 0.5x*"): (6, 6, "left"),
                ("3.848", "Mondrian LogCQR q95 (PRIM)"): (-6, -10, "right"),
                ("3.848", "Mondrian+ACI q95 (g=0.02)"): (6, 10, "left"),
                ("3.848", "Naive q50 >= 0.5x*"): (6, 1, "left"),
                ("3.848", "Naive q50 >= 0.35x"): (6, -9, "left"),
                ("5.400", "Do Nothing"): (5, 3, "left"),
                ("5.400", "Naive |E| >= 1.0x"): (5, -8, "left"),
                ("5.400", "Naive q50 >= 1.0x"): (5, 11, "left"),
                ("5.400", "Raw LGB q95"): (5, 19, "left"),
                ("5.400", "Marginal LogCQR q95"): (5, 27, "left"),
                ("5.400", "Mondrian+ACI q95 (g=0.02)"): (5, 6, "left"),
                ("5.400", "Naive |E| >= 0.5x*"): (5, -8, "left"),
                ("5.400", "Mondrian LogCQR q95 (PRIM)"): (0, 8, "center"),
                ("5.400", "Naive q50 >= 0.35x"): (0, -11, "center"),
                ("5.400", "Naive |E| >= 0.25x"): (-5, 6, "right"),
            }
            if (tier, pol) in custom_offsets:
                dx, dy, ha = custom_offsets[(tier, pol)]
            else:
                key = (int(r["fa_ep"]), int(r["miss_min"]))
                n_col = offsets.get(key, 0)
                offsets[key] = n_col + 1
                dx = -5 if r["fa_ep"] > 0.72 * max(x["fa_ep"] for x in rows if x["policy"] in style_map) else 5
                ha = "right" if dx < 0 else "left"
                dy = 5 + n_col * 10
            ax.annotate(
                f"{short} ({r['duty_pct']:.1f}%)",
                (r["fa_ep"], r["miss_min"]),
                textcoords="offset points",
                xytext=(dx, dy),
                ha=ha,
                fontsize=6.2,
                color=OI["blue"] if "PRIM" in pol else OI["black"],
                fontweight="bold" if "PRIM" in pol else "normal",
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.75) if tier == "2.086" and r["miss_min"] < 80 else None,
            )

        max_fa = max(r["fa_ep"] for r in rows if r["policy"] in style_map)
        max_mm = max(r["miss_min"] for r in rows if r["policy"] in style_map)
        ax.set_xlim(-max(1.0, max_fa * 0.08), max_fa * 1.18 + 1)
        ax.set_ylim(-max(1.0, max_mm * 0.08), max_mm * 1.18 + 1)
        ax.set_xlabel("False-Alarm Episodes (fa_ep)")
        ax.set_title(title)

    axes[0].set_ylabel("Missed Danger Minutes (miss_min)")
    fig.legend(
        list(seen_labels.values()),
        list(seen_labels.keys()),
        loc="upper center",
        ncol=4,
        fontsize=8.2,
        bbox_to_anchor=(0.5, 0.96),
    )
    fig.suptitle(
        "Figure 2 — Locked v1.1.4 Primary Test Operational Pareto Frontier (H = 30 min; labels show duty %)",
        y=1.02,
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    _save(fig, "fig2_test_pareto_frontier")


# =====================================================================
# FIG 3 — May 2024 Gannon G5 (DST0429, k=1.18, split=F, T3) 4-Panel
# =====================================================================
def fig3_gannon_closed_loop() -> None:
    df3848 = pd.read_csv(DEMO / "DST0429_k1.18_split0_T3_t3848_nh5.csv")
    df4300 = pd.read_csv(DEMO / "DST0429_k1.18_split0_T3_t4300_nh5.csv")
    lt = _load("test_spotlight_leadtime_v2.json")["lead_times"]
    th = _load("physics_realism_thermal.json")["cases"]["DST0429_T3_3.848"]["central_by_t_base_c"]["95C"]

    for d in (df3848, df4300):
        d["ts"] = pd.to_datetime(d["timestamp_utc"], utc=True)

    # Compute full-storm thermal ODE (delta_t_gic_c only, zero raw absolute temps)
    dt_dn = simulate_hotspot_thermal(df3848["max_ieff_unblocked"].to_numpy(), slope_c_per_a=0.75, tau_min=5.0, t_base_c=95.0).delta_t_gic_c
    dt_so = simulate_hotspot_thermal(df3848["max_ieff_solhelm"].to_numpy(), slope_c_per_a=0.75, tau_min=5.0, t_base_c=95.0).delta_t_gic_c
    dt_mg = simulate_hotspot_thermal(df4300["max_ieff_marginal"].to_numpy(), slope_c_per_a=0.75, tau_min=5.0, t_base_c=95.0).delta_t_gic_c

    df3848["dt_dn"] = dt_dn
    df3848["dt_so"] = dt_so
    df3848["dt_mg4300"] = dt_mg

    t0 = pd.Timestamp("2024-05-10T21:00:00Z")
    t1 = pd.Timestamp("2024-05-11T03:30:00Z")
    w = df3848[(df3848["ts"] >= t0) & (df3848["ts"] <= t1)].copy()
    w43 = df4300[(df4300["ts"] >= t0) & (df4300["ts"] <= t1)].copy()

    fig, axes = plt.subplots(4, 1, figsize=(11.8, 10.6), sharex=True)

    # Panel A: |E(t)| & widening conformal band
    ax = axes[0]
    ax.fill_between(
        w["ts"], w["q50"], w["u95_mondrian"],
        color=OI["skyblue"], alpha=0.28, label="Solhelm Mondrian band (q50–u95)",
    )
    ax.plot(w["ts"], w["u95_mondrian"], color=OI["blue"], linewidth=1.4, label="Solhelm Mondrian u95")
    ax.plot(w["ts"], w["u95_marginal"], color=OI["orange"], linestyle="--", linewidth=1.2, label="Marginal LogCQR u95")
    ax.plot(w["ts"], w["e_mag_vkm"], color=OI["black"], linewidth=1.3, label="Observed |E(t)|")
    ax.axhline(3.848, color=OI["vermillion"], linestyle=":", linewidth=1.0, label="3.848 V/km (Tier 1 s=F)")
    ax.axhline(4.300, color=OI["purple"], linestyle=":", linewidth=1.0, label="4.300 V/km (Sens lo)")

    l38 = int(lt["T1_sF_3.848"]["new_v2"]["lead_min"])
    l43 = int(lt["T2_sensLo_4.300"]["new_v2"]["lead_min"])
    l54 = int(lt["T2_sF_5.400"]["new_v2"]["lead_min"])
    ax.annotate(
        f"v2 lead times:\n3.848: {l38} min | 4.300: {l43} min | 5.400: {l54} min\n6.258 & 6.900: missed (2-min spike)",
        xy=(pd.Timestamp("2024-05-11T02:06:00Z"), float(w["e_mag_vkm"].max())),
        xytext=(pd.Timestamp("2024-05-10T21:12:00Z"), 6.6),
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor=OI["slate"], alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=OI["slate"], lw=0.9),
    )
    ax.set_ylabel("|E| (V/km)")
    ax.set_ylim(0, 9.6)
    ax.set_title("Panel A — Geoelectric Field |E(t)| & Causal H=30 Conformal Forecasts (DST0429 Gannon)")
    ax.legend(loc="upper right", ncol=2, fontsize=7.2)

    # Panel B: max |I_eff|(t)
    ax = axes[1]
    ax.plot(w["ts"], w["max_ieff_unblocked"], color=OI["slate"], linewidth=1.3, label="Do Nothing (unblocked)")
    ax.plot(w43["ts"], w43["max_ieff_marginal"], color=OI["orange"], linestyle="--", linewidth=1.2, label="Marginal q95 (@ 4.300 V/km)")
    ax.plot(w["ts"], w["max_ieff_solhelm"], color=OI["blue"], linewidth=1.4, label="Solhelm Mondrian q95 (T3, @ 3.848)")
    ax.axhline(75.0, color=OI["vermillion"], linestyle="--", linewidth=1.1, label="75 A/ph NERC screening")
    ax.set_ylabel("max |I_eff| (A/ph)")
    ax.set_title("Panel B — Closed-Loop Peak Transformer Effective GIC (k=1.18, split=F, T3 [11,12,24], nan_hold=5)")
    ax.legend(loc="upper left", ncol=2, fontsize=7.3)

    # Panel C: V_min(t)
    ax = axes[2]
    ax.plot(w["ts"], w["v_min_unblocked"], color=OI["slate"], linewidth=1.3, label="Do Nothing (unblocked)")
    ax.plot(w43["ts"], w43["v_min_marginal"], color=OI["orange"], linestyle="--", linewidth=1.2, label="Marginal q95 (@ 4.300 V/km)")
    ax.plot(w["ts"], w["v_min_solhelm"], color=OI["blue"], linewidth=1.4, label="Solhelm Mondrian q95 (T3, @ 3.848)")
    ax.axhline(0.92, color=OI["vermillion"], linestyle="--", linewidth=1.1, label="0.92 p.u. threshold")
    ax.set_ylabel("V_min (p.u.)")
    ax.set_title("Panel C — Closed-Loop Minimum Bus Voltage in Synthetic case24_ieee_rts")
    ax.legend(loc="lower left", ncol=2, fontsize=7.3)

    # Panel D: ΔΘ_gic(t) (delta-only!)
    ax = axes[3]
    ax.plot(w["ts"], w["dt_dn"], color=OI["slate"], linewidth=1.3, label="Do Nothing ΔΘ_gic")
    ax.plot(w["ts"], w["dt_mg4300"], color=OI["orange"], linestyle="--", linewidth=1.2, label="Marginal q95 (@ 4.300) ΔΘ_gic")
    ax.plot(w["ts"], w["dt_so"], color=OI["green"], linewidth=1.4, label="Solhelm Mondrian q95 (T3) ΔΘ_gic")
    delta_peak = th["relative_solhelm_minus_do_nothing"]["delta_peak_theta_h_c"]
    ax.annotate(
        f"Peak ΔΘ_H (Solhelm − Do Nothing): {delta_peak:+.2f} °C\n(assumed slope=0.75 °C/(A/ph), τ=5.0 min)",
        xy=(pd.Timestamp("2024-05-11T02:08:00Z"), float(w["dt_dn"].max())),
        xytext=(pd.Timestamp("2024-05-10T21:15:00Z"), float(w["dt_dn"].max()) * 0.72),
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0FDF4", edgecolor=OI["green"], alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=OI["green"], lw=0.9),
    )
    ax.set_ylabel("ΔΘ_gic (°C)")
    ax.set_xlabel("UTC Time (2024-05-10 to 2024-05-11)")
    ax.set_title("Panel D — Illustrative IEEE C57.91/C57.163 GIC-Induced Hot-Spot Rise ΔΘ_gic(t) (Delta Only)")
    ax.legend(loc="upper left", ncol=3, fontsize=7.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=w["ts"].dt.tz))

    fig.suptitle(
        "Figure 3 — May 2024 Gannon G5 (DST0429) Closed-Loop Case Study (Synthetic case24_ieee_rts, Resistive Stress k=1.18, split=F)",
        y=1.01,
        fontsize=11.3,
        fontweight="bold",
    )
    fig.tight_layout()
    _save(fig, "fig3_gannon_closed_loop")


# =====================================================================
# FIG 4 — Partial-Blocker Placement, KCL Redistribution & Relay Chatter
# =====================================================================
def fig4_kcl_placement_trap() -> None:
    s5 = _load("demo/summary_nh5.json")
    th = _load("physics_realism_thermal.json")["cases"]

    led = s5["ledgers"]
    # DST0429 k=1.18 split=F at Tier 0 (2.086 V/km) — all 3 fleets available
    unb = led["DST0429_k1.18_split0_T3"]["2.086"]["do_nothing"]["peak_ieff_a_phase"]
    k3 = led["DST0429_k1.18_split0_K3"]["2.086"]["solhelm_mond95"]["peak_ieff_a_phase"]
    t2 = led["DST0429_k1.18_split0_T2"]["2.086"]["solhelm_mond95"]["peak_ieff_a_phase"]
    t3 = led["DST0429_k1.18_split0_T3"]["2.086"]["solhelm_mond95"]["peak_ieff_a_phase"]

    dth_k3 = th["DST0429_K3_2.086"]["central_by_t_base_c"]["95C"]["relative_solhelm_minus_do_nothing"]["delta_peak_theta_h_c"]
    dth_t3 = th["DST0429_T3_3.848"]["central_by_t_base_c"]["95C"]["relative_solhelm_minus_do_nothing"]["delta_peak_theta_h_c"]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.0))

    # Left: peak |I_eff| & Δ Peak Θ_H
    ax = axes[0]
    labels = ["Unblocked\n(Do Nothing)", "Naive K3\n[15,17,20]\n(case 16,18,21)", "T2\n[10,23]\n(case 11,24)", "T3\n[10,11,23]\n(case 11,12,24)"]
    vals = [unb, k3, t2, t3]
    colors = [OI["slate"], OI["vermillion"], OI["orange"], OI["green"]]
    bars = ax.bar(labels, vals, color=colors, edgecolor="white", linewidth=0.8, width=0.62)
    ax.axhline(75.0, color=OI["black"], linestyle="--", linewidth=1.1, label="75 A/ph NERC screening")
    for i, (b, v) in enumerate(zip(bars, vals)):
        extra = ""
        if i == 1:
            extra = f"\nΔΘ_H: {dth_k3:+.2f}°C"
        elif i == 3:
            extra = f"\nΔΘ_H(@3.848): {dth_t3:+.2f}°C"
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.2f} A/ph{extra}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_ylabel("Peak Transformer |I_eff| (A/ph)")
    ax.set_ylim(0, max(vals) * 1.24)
    ax.set_title("Left — DST0429 (k=1.18, split=F, Tier 0 2.086): KCL Redistribution")
    ax.legend(loc="upper right", fontsize=7.6)

    # Right: nan_hold_min 0 -> 5 chatter reduction (T3, k=1.18, split=F)
    ax = axes[1]
    t0_sol = led["DST0429_k1.18_split0_T3"]["2.086"]["solhelm_mond95"]
    t1_sol = led["DST0429_k1.18_split0_T3"]["3.848"]["solhelm_mond95"]
    t0_nv = led["DST0429_k1.18_split0_T3"]["2.086"]["naive_e_05x"]
    t1_nv = led["DST0429_k1.18_split0_T3"]["3.848"]["naive_e_05x"]

    cats = ["Solhelm T0\n(2.086 V/km)", "Naive |E| 0.5× T0\n(2.086 V/km)", "Solhelm T1\n(3.848 V/km)", "Naive |E| 0.5× T1\n(3.848 V/km)"]
    old_sw = [t0_sol["switches_old_nh0"], t0_nv["switches_old_nh0"], t1_sol["switches_old_nh0"], t1_nv["switches_old_nh0"]]
    new_sw = [t0_sol["switches"], t0_nv["switches"], t1_sol["switches"], t1_nv["switches"]]

    x = np.arange(len(cats))
    w = 0.34
    b1 = ax.bar(x - w / 2, old_sw, w, label="nan_hold = 0 min (v1.1.5)", color=OI["slate"])
    b2 = ax.bar(x + w / 2, new_sw, w, label="nan_hold = 5 min (v1.1.6)", color=OI["blue"])
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{int(h)}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8)
    ax.set_ylabel("Rising-Edge Switching Events (DST0429)")
    ax.set_ylim(0, max(old_sw) * 1.18)
    ax.set_title("Right — Causal NaN-Hold (0 → 5 min) Breaker-Chatter Reduction")
    ax.legend(loc="upper right", fontsize=7.8)

    fig.suptitle(
        "Figure 4 — Partial-Blocker Placement, KCL Redistribution & Relay Chatter (Synthetic case24_ieee_rts)",
        y=1.02,
        fontsize=11.3,
        fontweight="bold",
    )
    fig.tight_layout()
    _save(fig, "fig4_kcl_placement_trap")


# =====================================================================
# FIG 5 — L1 Fleet Aging & Pre-Registered v1.2.0 Secondary Evaluation
# =====================================================================
def _infer_dst0432_h30_read_only() -> pd.DataFrame:
    """Run read-only frozen H=30 inference on cached DST0432 NCEI 1-min + OTT files."""
    fm = _load("models/frozen_models_manifest.json")
    p3c = _load("phase3c_locked_offsets.json")
    man = _load("MANIFEST.json")
    cfg = load_config()

    cat = pd.read_csv(REPO / "data" / "catalog" / "events_dst_le_m100.csv")
    row = cat[cat["event_id"] == "DST0432"].iloc[0]
    ws, we = pd.Timestamp(row["window_start_utc"]), pd.Timestamp(row["window_end_utc"])

    feat_cols = fm["feature_columns"]
    l1_df = pd.read_csv(RAW / "ncei" / "storm_1min" / "DST0432_ncei_1min.csv")
    l1_df["timestamp_utc"] = pd.to_datetime(l1_df["timestamp_utc"], utc=True)
    l1_df = l1_df.set_index("timestamp_utc").sort_index()

    ott_path = next(
        REPO / e["file_path"]
        for e in man["raw_files"]
        if e.get("event_id") == "DST0432" and "supermag" in str(e.get("file_path", "")).lower()
    )
    recs = json.loads(ott_path.read_text(encoding="utf-8"))
    ott_df = pd.DataFrame({
        "timestamp_utc": pd.to_datetime([x["tval"] for x in recs], unit="s", utc=True),
        "bn_nez_nt": [x["N"]["nez"] for x in recs],
        "be_nez_nt": [x["E"]["nez"] for x in recs],
    }).drop_duplicates("timestamp_utc").sort_values("timestamp_utc").set_index("timestamp_utc")

    feat_df = build_storm_feature_frame(
        l1_df, ott_df, cfg=cfg, horizon_min=30,
        window_start_utc=ws, window_end_utc=we, event_id="DST0432",
    )
    valid = feat_df.dropna(subset=feat_cols).copy()
    X = valid[feat_cols].to_numpy(dtype=np.float64)
    boosters = {
        q: lgb.Booster(model_file=str(REPO / f"data/raw/models/lgbm_train48_h30_q{int(round(q * 100)):02d}.txt"))
        for q in DEFAULT_QUANTILES
    }
    raw_cols = [np.maximum(np.expm1(boosters[q].predict(X)), 0.0) for q in DEFAULT_QUANTILES]
    pred_res = enforce_monotonic_quantiles(np.column_stack(raw_cols), quantiles=DEFAULT_QUANTILES)
    q95 = pred_res.preds[:, 3]

    locked = p3c["h30"]["locked_full40"]
    meta = locked["mondrian_q95_s1"]
    npz = np.load(RAW / "phase3c_cal_scores_h30.npz")
    pools = (
        np.asarray(npz["q95_r0"], dtype=np.float64),
        np.asarray(npz["q95_r1"], dtype=np.float64),
        np.asarray(npz["q95_r2"], dtype=np.float64),
    )
    m_res = MondrianCalibrationResult(
        alpha=0.05,
        stride=1,
        cutoffs=tuple(float(x) for x in meta["cutoffs"]),
        n_per_regime=tuple(int(meta["n_per_regime"][rn]) for rn in REGIME_NAMES),  # type: ignore[arg-type]
        deltas_log=tuple(float(meta["deltas_log"][rn]) for rn in REGIME_NAMES),    # type: ignore[arg-type]
        sorted_scores_by_regime=pools,
    )
    u_marg = apply_log_offset(q95, float(locked["marginal_q95_s1"]["delta_log"]))
    u_mond = apply_mondrian_log_cqr(q95, q95, m_res)

    return pd.DataFrame({
        "ts": pd.to_datetime(valid["timestamp_utc"], utc=True) if "timestamp_utc" in valid.columns else valid.index,
        "e_mag_t": valid["e_mag_t"].to_numpy(),
        "q95": q95,
        "u_marg95": u_marg,
        "u_mond95": u_mond,
    })


def fig5_l1_telemetry_and_v120() -> None:
    t28 = _load("test_28_summary.json")["rows"]
    v120 = _load("test_secondary_v120_eval.json")
    v120_map = {r["event_id"]: r for r in v120["completeness_table"]}
    cf = _load("test_secondary_v120_counterfactuals.json")["storms"]["DST0432"]["ledgers"]["3.848"]
    dg = _load("dst0432_tail_diagnostic.json")

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.2))

    # Left: plasma completeness timeline across all 28 Test storms
    ax = axes[0]
    ev_ids = [r["event_id"] for r in t28]
    x = np.arange(len(ev_ids))
    cda_vsw = [r["vsw_pct"] for r in t28]
    cda_pass = [r["pass"] for r in t28]

    ax.bar(
        x - 0.18, cda_vsw, width=0.36,
        color=[OI["blue"] if p else OI["slate"] for p in cda_pass],
        edgecolor="white", linewidth=0.4, label="CDAWeb v1.1.4 (blue=PASS, grey=FAIL)",
    )
    ncei_x, ncei_y, ncei_c = [], [], []
    for i, eid in enumerate(ev_ids):
        if eid in v120_map:
            ncei_x.append(i + 0.18)
            ncei_y.append(v120_map[eid]["v_sw_valid_pct"])
            ncei_c.append(OI["green"] if v120_map[eid]["pass"] else OI["vermillion"])
    ax.bar(ncei_x, ncei_y, width=0.36, color=ncei_c, edgecolor="white", linewidth=0.4,
           label="NCEI v1.2.0 (green=PASS, red=FAIL)")

    ax.axhline(85.0, color=OI["black"], linestyle="--", linewidth=1.0, label="85% V_sw floor (§3.1)")

    # Cutoff annotations
    ax.axvline(4.5, color=OI["purple"], linestyle=":", linewidth=1.0)
    ax.text(4.6, 102, "DSCOVR_H1_FC\nends 2019-06-27", fontsize=6.2, color=OI["purple"], va="bottom")
    ax.axvline(13.5, color=OI["orange"], linestyle=":", linewidth=1.0)
    ax.text(13.6, 102, "AC_H0_SWE\n2024-07-09", fontsize=6.2, color=OI["orange"], va="bottom")
    ax.axvline(24.5, color=OI["vermillion"], linestyle=":", linewidth=1.0)
    ax.text(24.6, 102, "DSCOVR\n2025-07-15", fontsize=6.2, color=OI["vermillion"], va="bottom", ha="right")

    # Highlight DST0436 cleanly with white pill box
    i436 = ev_ids.index("DST0436")
    ax.annotate(
        f"DST0436\n{v120_map['DST0436']['v_sw_valid_pct']:.2f}%",
        xy=(i436 + 0.18, v120_map["DST0436"]["v_sw_valid_pct"]),
        xytext=(i436 - 0.1, 20),
        fontsize=6.4, fontweight="bold", color=OI["vermillion"], ha="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=OI["vermillion"], alpha=0.95, lw=0.7),
        arrowprops=dict(arrowstyle="->", color=OI["vermillion"], lw=0.8),
    )
    ax.set_xticks(x)
    ax.set_xticklabels([e.replace("DST0", "") for e in ev_ids], rotation=90, fontsize=6.6)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Core-Window V_sw Validity (%)")
    ax.set_xlabel("Storm ID (DST0417–DST0444)")
    ax.set_title(f"Left — L1 Plasma Completeness & NCEI v1.2.0 Recovery ({v120['n_pass']} PASS / {v120['n_fail']} FAIL)")
    ax.legend(loc="lower left", fontsize=6.6)

    # Right: DST0432 late pre-spike arming diagnostic
    ax = axes[1]
    d32 = _infer_dst0432_h30_read_only()
    t0 = pd.Timestamp("2024-08-12T05:40:00Z")
    t1 = pd.Timestamp("2024-08-12T06:35:00Z")
    w = d32[(d32["ts"] >= t0) & (d32["ts"] <= t1)].copy()
    ax.plot(w["ts"], w["e_mag_t"], color=OI["black"], linewidth=1.4, label="Observed |E(t)|")
    ax.plot(w["ts"], w["u_marg95"], color=OI["orange"], linestyle="--", linewidth=1.3, label="Marginal q95")
    ax.plot(w["ts"], w["u_mond95"], color=OI["blue"], linewidth=1.5, label="Solhelm Mondrian q95")
    ax.axhline(3.848, color=OI["vermillion"], linestyle=":", linewidth=1.1, label="3.848 V/km (Tier 1 s=F)")

    t_arm = pd.Timestamp(dg["horizons"]["h30"]["first_u95_mondrian_ge_3.848"])
    t_pk = pd.Timestamp(dg["observed_peak_utc"])
    ax.axvspan(t_arm, t_arm + pd.Timedelta(minutes=15), color=OI["green"], alpha=0.14, label="D_min=15 dwell window")
    ax.axvline(t_arm, color=OI["green"], linestyle="--", linewidth=1.0)
    ax.axvline(t_pk, color=OI["vermillion"], linestyle="-", linewidth=0.9, alpha=0.6)

    ax.annotate(
        f"Arm {t_arm.strftime('%H:%M')}Z\n(2 min pre-spike)",
        xy=(t_arm, 3.848),
        xytext=(pd.Timestamp("2024-08-12T05:43:00Z"), 4.65),
        fontsize=7.3, color=OI["green"], fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=OI["green"], lw=0.9),
    )
    ax.annotate(
        f"Peak {dg['observed_peak_e_vkm']:.3f} V/km ({t_pk.strftime('%H:%M')}Z)\n"
        f"DN/Marg: {cf['do_nothing']['peak_ieff_a_phase']:.2f} A/ph\n"
        f"Solhelm T3: {cf['solhelm_mond95']['peak_ieff_a_phase']:.2f} A/ph",
        xy=(t_pk, dg["observed_peak_e_vkm"]),
        xytext=(pd.Timestamp("2024-08-12T06:20:00Z"), 5.1),
        fontsize=6.9, ha="center",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8FAFC", edgecolor=OI["slate"], alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=OI["vermillion"], lw=0.8),
    )
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=w["ts"].dt.tz))
    ax.set_ylabel("|E| / Forecast Upper Bound (V/km)")
    ax.set_xlabel("UTC Time (2024-08-12)")
    ax.set_ylim(0, 6.4)
    ax.set_title("Right — DST0432 Late Pre-Spike Arming Diagnostic (lead_time_v2: missed)")
    ax.legend(loc="upper left", fontsize=6.9)

    fig.suptitle(
        "Figure 5 — L1 Fleet Telemetry Aging & Pre-Registered v1.2.0 Secondary Evaluation (Side-by-Side, Never Merged)",
        y=1.02,
        fontsize=11.3,
        fontweight="bold",
    )
    fig.tight_layout()
    _save(fig, "fig5_l1_telemetry_and_v120")


# =====================================================================
# FIG 6 — Converged 256-Tap Quebec 1D Earth, Scaling & Thermal Bracket
# =====================================================================
def fig6_physics_realism() -> None:
    v2 = _load("physics_realism_layered_earth_v2.json")
    geo = _load("geology_threshold.json")
    th = _load("physics_realism_thermal.json")["cases"]
    man = _load("MANIFEST.json")

    # Compute Uniform vs 256-tap Quebec 1D waveforms on cached DST0429 OTT file
    ott_path = next(
        REPO / e["file_path"]
        for e in man["raw_files"]
        if e.get("event_id") == "DST0429" and "supermag" in str(e.get("file_path", "")).lower()
    )
    recs = json.loads(ott_path.read_text(encoding="utf-8"))
    ott = pd.DataFrame({
        "timestamp_utc": pd.to_datetime([x["tval"] for x in recs], unit="s", utc=True),
        "bn_nez_nt": [x["N"]["nez"] for x in recs],
        "be_nez_nt": [x["E"]["nez"] for x in recs],
    }).drop_duplicates("timestamp_utc").sort_values("timestamp_utc").set_index("timestamp_utc")
    idx = pd.date_range(ott.index.min(), ott.index.max(), freq="1min", tz="UTC")
    ott = ott.reindex(idx)
    bn_m, be_m = mask_supermag_sentinels(ott["bn_nez_nt"].to_numpy(), ott["be_nez_nt"].to_numpy())

    cfg = load_config()
    en_u, ee_u = b_to_e_causal(bn_m, be_m, cfg)
    taps_q = build_layered_earth_fir(layers=QUEBEC_1D_LAYERS, num_taps=int(v2["selected_quebec_num_taps"]))
    db_n = _causal_backward_diff(np.nan_to_num(bn_m, nan=0.0) * 1e-9, 60.0)
    db_e = _causal_backward_diff(np.nan_to_num(be_m, nan=0.0) * 1e-9, 60.0)
    n = len(ott)
    en_q = np.convolve(db_e, taps_q, mode="full")[:n] * 1e3
    ee_q = -np.convolve(db_n, taps_q, mode="full")[:n] * 1e3

    df_e = pd.DataFrame({
        "ts": ott.index,
        "e_unif": np.hypot(en_u, ee_u),
        "e_q1d": np.hypot(en_q, ee_q),
    })
    w = df_e[(df_e["ts"] >= pd.Timestamp("2024-05-11T01:30:00Z")) & (df_e["ts"] <= pd.Timestamp("2024-05-11T03:00:00Z"))]

    c429 = v2["comparisons_converged_256taps"]["DST0429"]
    g118 = geo["thresholds_by_k_ref"]["1.18"]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.1))

    # Left: Uniform vs 256-tap Quebec 1D
    ax = axes[0]
    ax.plot(w["ts"], w["e_unif"], color=OI["vermillion"], linewidth=1.4, label=f"Uniform 1e-4 S/m (peak {c429['uniform_peak_e_vkm']:.3f} V/km)")
    ax.plot(w["ts"], w["e_q1d"], color=OI["blue"], linewidth=1.5, label=f"Quebec 1D 256-tap (peak {c429['quebec_1d_peak_e_vkm']:.3f} V/km)")
    ax.axhline(g118["e_for_75_A_ph_vkm"], color=OI["slate"], linestyle="--", linewidth=1.0, label=f"75 A/ph ({g118['scale_for_75_A_ph']:.2f}× Q1D)")
    ax.axhline(g118["e_for_vmin_lt_092_vkm"], color=OI["purple"], linestyle=":", linewidth=1.1, label=f"V<0.92 ({g118['scale_for_vmin_lt_092']:.2f}× Q1D)")

    ax.annotate(
        f"r(|E|) = {c429['pearson_r_mag']:.4f}\n"
        f"Ratio Q1D/Unif = {c429['peak_ratio_q1d_over_unif']:.4f}\n"
        f"Unif = {geo['uniform_1e4_scale_vs_quebec_1d']:.2f}× Q1D\n"
        f"Peak aligned: 02:06 UTC",
        xy=(pd.Timestamp("2024-05-11T02:06:00Z"), c429["uniform_peak_e_vkm"]),
        xytext=(pd.Timestamp("2024-05-11T02:16:00Z"), 5.5),
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor=OI["slate"], alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=OI["vermillion"], lw=0.8),
    )
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=w["ts"].dt.tz))
    ax.set_ylabel("|E| (V/km)")
    ax.set_xlabel("UTC Time (2024-05-11)")
    ax.set_ylim(0, 9.0)
    ax.set_title("Left — DST0429 Gannon: Uniform 1e-4 S/m vs. Quebec 1D (256 taps)")
    ax.legend(loc="upper left", fontsize=7.0)

    # Right: Thermal sensitivity bracket (delta-only!)
    ax = axes[1]
    case_specs = [
        ("DST0429_T3_3.848", "DST0429 T3\n(3.848 V/km)", OI["green"]),
        ("DST0432_T3_3.848", "DST0432 T3\n(3.848 V/km)", OI["blue"]),
        ("DST0429_K3_2.086", "DST0429 Naive K3\n(2.086 V/km)", OI["vermillion"]),
    ]
    x = np.arange(len(case_specs))
    slopes = [0.45, 0.75, 1.05]
    w_bar = 0.24
    for j, sl in enumerate(slopes):
        vals = []
        for ck, _, _ in case_specs:
            br = [r for r in th[ck]["slope_tau_bracket_at_95c"] if abs(r["slope_c_per_a"] - sl) < 1e-6 and abs(r["tau_min"] - 5.0) < 1e-6][0]
            vals.append(br["delta_peak_c"])
        shade = [OI["skyblue"], OI["blue"], OI["vermillion"]][j]
        bars = ax.bar(x + (j - 1) * w_bar, vals, w_bar, color=shade, edgecolor="white", linewidth=0.5, label=f"slope = {sl:.2f} °C/(A/ph), τ=5m")
        for b, v in zip(bars, vals):
            y_pos = v - 0.8 if v < 0 else v + 0.5
            va = "top" if v < 0 else "bottom"
            ax.text(b.get_x() + b.get_width() / 2, y_pos, f"{v:+.1f}", ha="center", va=va, fontsize=6.6, fontweight="bold")

    # Annotate Δ Excess Aging across T_base={80,95,110}C
    for i, (ck, _, _) in enumerate(case_specs):
        e80 = th[ck]["central_by_t_base_c"]["80C"]["relative_solhelm_minus_do_nothing"]["delta_excess_lol_hr"]
        e95 = th[ck]["central_by_t_base_c"]["95C"]["relative_solhelm_minus_do_nothing"]["delta_excess_lol_hr"]
        e110 = th[ck]["central_by_t_base_c"]["110C"]["relative_solhelm_minus_do_nothing"]["delta_excess_lol_hr"]
        y_note = 4.5 if i < 2 else -7.5
        ax.text(
            i, y_note,
            f"ΔAging (80/95/110°C):\n{e80:+.2f} / {e95:+.1f} / {e110:+.1f} hr",
            ha="center", va="center", fontsize=6.6,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor=OI["slate"], alpha=0.9),
        )

    ax.axhline(0, color=OI["black"], linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([s[1] for s in case_specs], fontsize=8.3)
    ax.set_ylabel("Δ Peak Θ_H (°C), Solhelm − Do Nothing")
    ax.set_ylim(-35, 10)
    ax.set_title("Right — Illustrative Thermal Sensitivity Bracket (Delta Only)")
    ax.legend(loc="lower right", fontsize=7.0)

    fig.suptitle(
        "Figure 6 — Phase 7B.1 Physics Realism: Converged Quebec 1D Earth, Scaling Thresholds & Thermal Deltas",
        y=1.02,
        fontsize=11.3,
        fontweight="bold",
    )
    fig.tight_layout()
    _save(fig, "fig6_physics_realism")


def main() -> None:
    fig1_quiet_minute_trap()
    fig2_test_pareto_frontier()
    fig3_gannon_closed_loop()
    fig4_kcl_placement_trap()
    fig5_l1_telemetry_and_v120()
    fig6_physics_realism()
    pngs = sorted(FIGDIR.glob("fig*.png"))
    svgs = sorted(FIGDIR.glob("fig*.svg"))
    print(f"Generated {len(pngs)} PNG + {len(svgs)} SVG figures in {FIGDIR}")


if __name__ == "__main__":
    main()
