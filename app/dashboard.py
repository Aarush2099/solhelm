"""Solhelm Read-Only Storm Replay Dashboard (Phase 5B.1).

Launch:
    streamlit run app/dashboard.py

Strictly read-only: zero model changes, zero power-flow re-solving, zero writes to artifacts.
Provisional Holdout events are never referenced, listed, or loaded.
"""

from __future__ import annotations

import sys
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from solhelm.app_data import (
    BG_COLOR,
    CARD_BG,
    FLEET_DESCRIPTIONS,
    PEAK_MAP_END,
    PEAK_MAP_START,
    PEAK_MAP_STORM,
    POLICY_KEYS,
    POLICY_LABELS,
    PRESETS,
    STORM_LABELS,
    TEXT_COLOR,
    build_availability_matrix,
    build_forecast_figure,
    build_full_results_table,
    build_grid_map_figure,
    build_voltage_gic_figure,
    compute_ledger_from_df,
    format_map_title_and_pill,
    format_regime_label,
    format_utc_clock,
    get_case24_topology,
    get_summary_ledger_slice,
    load_peak_bus_maps,
    load_provenance_summary,
    load_replay_df,
    load_summary_nh5,
    load_target_y,
    naive_utc_to_index,
    timestamp_to_naive_utc,
    verify_manifest_artifacts,
    window_bounds,
)

st.set_page_config(
    page_title="Solhelm — Storm Replay Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Dark high-contrast styling + zero dim/fade during fragment refreshes
st.markdown(
    f"""
    <style>
      .stApp {{ background-color: {BG_COLOR}; color: {TEXT_COLOR}; }}
      header[data-testid="stHeader"] {{ height: 2.1rem; background: rgba(11,15,25,0.85); }}
      .block-container {{ padding-top: 2.35rem; padding-bottom: 0.9rem; max-width: 1580px; }}
      [data-stale="true"] {{ opacity: 1 !important; transition: none !important; }}
      .solhelm-banner {{
        background: linear-gradient(90deg, rgba(17,24,39,0.98) 0%, rgba(15,23,42,0.96) 100%);
        border: 1px solid rgba(34,211,238,0.24);
        border-radius: 8px;
        padding: 0.42rem 0.9rem;
        margin-bottom: 0.40rem;
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        gap: 1rem;
      }}
      .solhelm-title {{ font-size: 1.22rem; font-weight: 700; color: #F8FAFC; margin: 0; white-space: nowrap; }}
      .solhelm-sub {{ font-size: 0.76rem; color: #CBD5E1; margin: 0; }}
      .headline-strip {{
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 0.55rem;
        margin: 0.32rem 0 0.38rem 0;
      }}
      .hl-card {{
        background: {CARD_BG};
        border: 1px solid rgba(148,163,184,0.22);
        border-radius: 7px;
        padding: 0.42rem 0.75rem;
      }}
      .hl-card-cyan {{ border-color: rgba(34,211,238,0.55); }}
      .hl-label {{ font-size: 0.70rem; color: #94A3B8; text-transform: uppercase; letter-spacing: 0.03em; }}
      .hl-value {{ font-size: 1.05rem; font-weight: 700; color: #F8FAFC; font-variant-numeric: tabular-nums; margin-top: 0.06rem; }}
      .hl-sub {{ font-size: 0.72rem; color: #CBD5E1; font-variant-numeric: tabular-nums; }}
      .ledger-grid {{
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 0.65rem;
        margin-top: 0.25rem;
      }}
      .ledger-card {{
        background: {CARD_BG};
        border: 1px solid rgba(148,163,184,0.24);
        border-radius: 8px;
        padding: 0.55rem 0.75rem;
      }}
      .ledger-card-solhelm {{
        border-color: rgba(34,211,238,0.62);
        box-shadow: 0 0 12px rgba(34,211,238,0.10);
      }}
      .ledger-head {{
        font-size: 0.88rem; font-weight: 700; margin-bottom: 0.25rem; color: #F8FAFC;
      }}
      .ledger-colhdr {{
        display: flex; justify-content: space-between; font-size: 0.71rem; font-weight: 600;
        color: #E2E8F0; padding-bottom: 0.16rem; border-bottom: 1px solid rgba(148,163,184,0.26);
        margin-bottom: 0.14rem;
      }}
      .ledger-row {{
        display: flex; justify-content: space-between; font-size: 0.77rem;
        padding: 0.13rem 0; border-bottom: 1px solid rgba(148,163,184,0.10);
      }}
      .ledger-lbl {{ color: #CBD5E1; }}
      .ledger-val {{ color: #F8FAFC; font-variant-numeric: tabular-nums; font-weight: 700; }}
      .ledger-sep {{ color: #94A3B8; margin: 0 0.14rem; }}
      .ledger-val-full {{ color: #E2E8F0; font-variant-numeric: tabular-nums; font-weight: 500; }}
      .regime-pill {{
        display: inline-block; padding: 0.14rem 0.56rem; border-radius: 999px;
        font-size: 0.74rem; font-weight: 700; margin-left: 0.45rem; color: #F8FAFC;
      }}
      div[data-testid="stButton"] button {{
        border-radius: 6px; font-size: 0.79rem; padding: 0.26rem 0.55rem; min-height: 2.0rem;
      }}
      div[data-testid="stAlert"] {{ padding: 0.42rem 0.75rem; margin: 0.20rem 0 0.32rem 0; font-size: 0.80rem; }}
      .stProgress {{ margin-top: 0.12rem; margin-bottom: 0.24rem; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached read-only loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def cached_provenance() -> list[dict[str, Any]]:
    return verify_manifest_artifacts()


@st.cache_data(show_spinner=False)
def cached_topology() -> dict[str, Any]:
    return get_case24_topology()


@st.cache_data(show_spinner=False)
def cached_summary() -> dict[str, Any]:
    return load_summary_nh5()


@st.cache_data(show_spinner=False)
def cached_availability() -> pd.DataFrame:
    return build_availability_matrix()


@st.cache_resource(show_spinner=False)
def cached_replay(file_path: str) -> pd.DataFrame:
    return load_replay_df(file_path)


@st.cache_resource(show_spinner=False)
def cached_targets(storm_id: str, file_path: str) -> np.ndarray:
    df = load_replay_df(file_path)
    return load_target_y(storm_id, df["timestamp_utc"])


@st.cache_resource(show_spinner=False)
def cached_peak_maps() -> tuple[dict[tuple[float, int, str, int, str], pd.DataFrame], dict[tuple[float, int, str, int, str], pd.DataFrame]]:
    vdf, gdf = load_peak_bus_maps()
    v_idx: dict[tuple[float, int, str, int, str], pd.DataFrame] = {}
    g_idx: dict[tuple[float, int, str, int, str], pd.DataFrame] = {}
    v_dedup = vdf.drop_duplicates(subset=["k_ref", "split", "fleet_id", "armed", "timestamp_utc", "bus_id"])
    g_dedup = gdf.drop_duplicates(subset=["k_ref", "split", "fleet_id", "armed", "timestamp_utc", "bus_id"])
    for key, grp in v_dedup.groupby(["k_ref", "split", "fleet_id", "armed", "timestamp_utc"], sort=False):
        v_idx[(float(key[0]), int(key[1]), str(key[2]), int(key[3]), str(key[4]))] = grp
    for key, grp in g_dedup.groupby(["k_ref", "split", "fleet_id", "armed", "timestamp_utc"], sort=False):
        g_idx[(float(key[0]), int(key[1]), str(key[2]), int(key[3]), str(key[4]))] = grp
    return v_idx, g_idx


@st.cache_data(show_spinner=False)
def cached_provenance_summary() -> dict[str, Any]:
    return load_provenance_summary()


@st.cache_data(show_spinner=False)
def cached_full_results_df() -> pd.DataFrame:
    return build_full_results_table(cached_summary(), cached_topology()["fleet_mapping"])


@st.cache_resource(show_spinner=False)
def cached_base_forecast_dict(file_path: str, threshold_vkm: float, win_start: int, win_end: int, height: int = 435) -> dict[str, Any]:
    df_ = cached_replay(file_path)
    return build_forecast_figure(df_, threshold_vkm, win_start, win_start, win_end, height=height).to_dict()


@st.cache_resource(show_spinner=False)
def cached_base_vg_dict(file_path: str, win_start: int, win_end: int, show_naive: bool, height: int = 300) -> dict[str, Any]:
    df_ = cached_replay(file_path)
    return build_voltage_gic_figure(df_, win_start, win_start, win_end, show_naive=show_naive, height=height).to_dict()


def _move_cursor_shapes(fig_dict: dict[str, Any], ts_iso: str, new_ann0: str | None = None) -> dict[str, Any]:
    """Update precomputed yellow cursor line(s) in-place on a shallow copy (<1 ms)."""
    out = dict(fig_dict)
    layout = dict(fig_dict["layout"])
    shapes = []
    for sh in layout.get("shapes", ()):
        if sh.get("type") == "line" and sh.get("line", {}).get("color") == "#FDE047":
            sh2 = dict(sh)
            sh2["x0"] = ts_iso
            sh2["x1"] = ts_iso
            shapes.append(sh2)
        else:
            shapes.append(sh)
    layout["shapes"] = shapes
    if new_ann0 is not None and layout.get("annotations"):
        anns = list(layout["annotations"])
        a0 = dict(anns[0])
        a0["text"] = new_ann0
        anns[0] = a0
        layout["annotations"] = anns
    out["layout"] = layout
    return out


@st.cache_data(show_spinner=False)
def cached_full_ledger(file_path: str, storm_id: str, threshold_vkm: float) -> dict[str, dict[str, Any]]:
    df_ = cached_replay(file_path)
    y_arr = cached_targets(storm_id, file_path)
    return compute_ledger_from_df(df_, y_arr, threshold_vkm, end_idx=None)


# ---------------------------------------------------------------------------
# Compact header + SHA-256 verification banner
# ---------------------------------------------------------------------------
prov_rows = cached_provenance()
bad_prov = [r for r in prov_rows if not r["verified"]]
verify_badge = (
    f"✓ {len(prov_rows)}/{len(prov_rows)} SHA-256 verified"
    if not bad_prov
    else f"⚠ {len(bad_prov)} SHA-256 MISMATCH"
)

st.markdown(
    f"""
    <div class="solhelm-banner">
      <div class="solhelm-title">Solhelm — Storm Replay Dashboard</div>
      <div class="solhelm-sub">
        Read-only replay of frozen v1.1.4 H=30 forecasts &amp; v1.1.6 (nan_hold=5) dispatch on synthetic
        <code>case24_ieee_rts</code> &bull; Zero re-solving &bull; Holdout sealed &bull; {verify_badge}
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if bad_prov:
    st.error(
        f"SHA-256 VERIFICATION FAILED on {len(bad_prov)} / {len(prov_rows)} artifact(s) against "
        "`data/raw/MANIFEST.json`:\n"
        + "\n".join(f"- `{r['file']}` (expected `{r['expected_sha256']}`, got `{r['sha256']}`)" for r in bad_prov[:10])
    )

avail = cached_availability()
if avail.empty:
    st.error("No `*_nh5.csv` artifacts found under `data/raw/demo/`. Generate Phase 5A.2 artifacts locally before launching.")
    st.stop()

summary = cached_summary()
topology = cached_topology()
fleet_map = topology["fleet_mapping"]

# ---------------------------------------------------------------------------
# Session state initialization (single source of truth: t_idx)
# ---------------------------------------------------------------------------
if "sel_storm" not in st.session_state:
    p0 = PRESETS[0]
    st.session_state.active_preset = p0.preset_id
    st.session_state.sel_storm = p0.storm_id
    st.session_state.sel_config = (p0.k_ref, p0.split)
    st.session_state.sel_fleet = p0.fleet_id
    st.session_state.sel_thr = p0.threshold_vkm
    st.session_state.win_mode = "Peak"
    st.session_state.playing = False
    st.session_state.just_started_play = False
    st.session_state.speed = 1.0
    st.session_state.stride = 12
    st.session_state.t_idx = None
    st.session_state.slider_gen = 0
    st.session_state.last_key = None


def _bump_slider_gen() -> None:
    st.session_state.slider_gen = int(st.session_state.get("slider_gen", 0)) + 1


def _apply_preset(preset) -> None:
    st.session_state.active_preset = preset.preset_id
    st.session_state.sel_storm = preset.storm_id
    st.session_state.sel_config = (preset.k_ref, preset.split)
    st.session_state.sel_fleet = preset.fleet_id
    st.session_state.sel_thr = preset.threshold_vkm
    st.session_state.win_mode = "Peak"
    st.session_state.playing = False
    st.session_state.just_started_play = False
    st.session_state.t_idx = None
    _bump_slider_gen()


# ---------------------------------------------------------------------------
# Control bar: 4 Presets (top)
# ---------------------------------------------------------------------------
p_cols = st.columns(len(PRESETS))
for col, preset in zip(p_cols, PRESETS):
    is_active = st.session_state.active_preset == preset.preset_id
    with col:
        if st.button(
            preset.label,
            key=f"btn_{preset.preset_id}",
            type="primary" if is_active else "secondary",
            width="stretch",
        ):
            _apply_preset(preset)
            st.rerun()

# Read current selection from session state so Headline Strip renders directly below Presets
sel_storm = st.session_state.sel_storm
sel_config = st.session_state.sel_config
sel_fleet = st.session_state.sel_fleet
sel_thr = st.session_state.sel_thr
win_mode = st.session_state.win_mode

matched_preset = next(
    (
        p for p in PRESETS
        if p.storm_id == sel_storm and p.k_ref == sel_config[0] and p.split == sel_config[1]
        and p.fleet_id == sel_fleet and abs(p.threshold_vkm - sel_thr) < 1e-6
    ),
    None,
)
st.session_state.active_preset = matched_preset.preset_id if matched_preset else None

# Dynamic 4-number Headline Strip directly under Presets (all values from summary_nh5.json)
hl_slice = get_summary_ledger_slice(summary, sel_storm, sel_config[0], sel_config[1], sel_fleet, sel_thr)
dn_s = hl_slice["do_nothing"]
nv_s = hl_slice["naive_e_05x"]
mg_s = hl_slice["marginal_q95"]
so_s = hl_slice["solhelm_mond95"]

if matched_preset and matched_preset.preset_id == "marginal_fails":
    cmp_label = "Marginal CQR q95"
    cmp_val = f"{mg_s['peak_ieff_a_phase']:.2f} A/ph"
    cmp_sub = f"{mg_s['min_lt_0.92']} min < 0.92 • {mg_s['armed_duty_pct']:.2f}% duty"
elif matched_preset and matched_preset.preset_id == "false_alarm_control":
    cmp_label = "False-Alarm Cost (All Active)"
    cmp_val = f"{so_s['fa_switches']} FA sw"
    cmp_sub = f"{so_s['armed_duty_pct']:.2f}% duty • 0 crossings"
elif matched_preset and matched_preset.preset_id == "naive_kcl_trap":
    delta_i = so_s["peak_ieff_a_phase"] - dn_s["peak_ieff_a_phase"]
    cmp_label = "KCL Redistribution (K3 − Unb)"
    cmp_val = f"{delta_i:+.2f} A/ph"
    cmp_sub = f"{dn_s['peak_ieff_a_phase']:.2f} → {so_s['peak_ieff_a_phase']:.2f} A/ph"
else:
    cmp_label = "Marginal CQR q95"
    cmp_val = f"{mg_s['peak_ieff_a_phase']:.2f} A/ph"
    cmp_sub = f"{mg_s['min_ge_75a']} min ≥ 75 • {mg_s['switches']} sw"

st.markdown(
    f"""
    <div class="headline-strip">
      <div class="hl-card">
        <div class="hl-label">Do Nothing Peak |I_eff|</div>
        <div class="hl-value">{dn_s['peak_ieff_a_phase']:.2f} A/ph</div>
        <div class="hl-sub">V_min {dn_s['v_min_pu']:.6f} p.u. &bull; {dn_s['min_ge_75a']} min ≥ 75</div>
      </div>
      <div class="hl-card hl-card-cyan">
        <div class="hl-label">Solhelm Peak |I_eff| ({sel_fleet})</div>
        <div class="hl-value">{so_s['peak_ieff_a_phase']:.2f} A/ph</div>
        <div class="hl-sub">V_min {so_s['v_min_pu']:.6f} p.u. &bull; {so_s['switches']} sw &bull; {so_s['armed_duty_pct']:.2f}% duty</div>
      </div>
      <div class="hl-card">
        <div class="hl-label">Min &lt; 0.92 p.u. (Do Nothing → Solhelm)</div>
        <div class="hl-value">{dn_s['min_lt_0.92']} → {so_s['min_lt_0.92']} min</div>
        <div class="hl-sub">Threshold {sel_thr:.3f} V/km &bull; k_ref={sel_config[0]:.2f}, split={'on' if sel_config[1] else 'off'}</div>
      </div>
      <div class="hl-card">
        <div class="hl-label">{cmp_label}</div>
        <div class="hl-value">{cmp_val}</div>
        <div class="hl-sub">{cmp_sub}</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Dynamic callouts read from summary_nh5.json
if matched_preset and matched_preset.preset_id == "naive_kcl_trap":
    st.warning(
        f"Naive placement raises peak transformer GIC {dn_s['peak_ieff_a_phase']:.2f} → "
        f"{so_s['peak_ieff_a_phase']:.2f} A/ph via KCL redistribution in this synthetic test grid "
        f"(blocking non-transformer buses {fleet_map[sel_fleet]['label']})."
    )
elif matched_preset and matched_preset.preset_id == "marginal_fails":
    st.info(
        f"Marginal CQR misses the breach ({mg_s['peak_ieff_a_phase']:.2f} A/ph, "
        f"{mg_s['min_lt_0.92']} min < 0.92 p.u., {mg_s['armed_duty_pct']:.2f}% duty) vs "
        f"Solhelm Mondrian ({so_s['peak_ieff_a_phase']:.2f} A/ph, "
        f"{so_s['min_lt_0.92']} min < 0.92 p.u., {so_s['armed_duty_pct']:.2f}% duty) "
        f"in this synthetic test grid."
    )

# Resolve replay DataFrame & active window BEFORE playback controls
av_s = avail[avail["storm_id"] == sel_storm]
av_sc = av_s[(av_s["k_ref"] == sel_config[0]) & (av_s["split"] == sel_config[1])]
av_scf = av_sc[av_sc["fleet_id"] == sel_fleet]
file_match = av_scf[np.isclose(av_scf["threshold_vkm"], sel_thr)]
if file_match.empty:
    st.error("Selected combination is not available on disk.")
    st.stop()
file_path = str(file_match["file_path"].iloc[0])

df = cached_replay(file_path)
y_target = cached_targets(sel_storm, file_path)
full_ledger = cached_full_ledger(file_path, sel_storm, sel_thr)
win_start, win_end = window_bounds(df, sel_storm, win_mode)

combo_key = (sel_storm, sel_config[0], sel_config[1], sel_fleet, sel_thr, win_mode)
if st.session_state.last_key != combo_key or st.session_state.t_idx is None:
    # Default landing frame: peak |E| minute inside active window
    peak_local = int(np.nanargmax(df["e_mag_vkm"].iloc[win_start : win_end + 1].to_numpy()))
    st.session_state.t_idx = int(win_start + peak_local)
    st.session_state.last_key = combo_key
    st.session_state.playing = False
    st.session_state.just_started_play = False

st.session_state.t_idx = int(np.clip(st.session_state.t_idx, win_start, win_end))

# ---------------------------------------------------------------------------
# Playback controls & UTC scrubber (ALL OUTSIDE @st.fragment)
# ---------------------------------------------------------------------------
pb_cols = st.columns([0.72, 0.68, 0.80, 0.85, 1.05, 1.40, 1.10])
with pb_cols[0]:
    if st.button("▶ Play" if not st.session_state.playing else "⏸ Pause", key="btn_play_pause", width="stretch"):
        if not st.session_state.playing:
            if st.session_state.t_idx >= win_end:
                st.session_state.t_idx = win_start
            st.session_state.playing = True
            st.session_state.just_started_play = True
        else:
            st.session_state.playing = False
            st.session_state.just_started_play = False
        st.rerun()
with pb_cols[1]:
    if st.button("⏮ Start", key="btn_start", width="stretch"):
        st.session_state.playing = False
        st.session_state.just_started_play = False
        st.session_state.t_idx = win_start
        _bump_slider_gen()
        st.rerun()
with pb_cols[2]:
    if st.button("⚡ Peak |E|", key="btn_peak", width="stretch"):
        st.session_state.playing = False
        st.session_state.just_started_play = False
        pk_local = int(np.nanargmax(df["e_mag_vkm"].iloc[win_start : win_end + 1].to_numpy()))
        st.session_state.t_idx = int(win_start + pk_local)
        _bump_slider_gen()
        st.rerun()
with pb_cols[3]:
    speed_opts = [0.5, 1.0, 2.0, 4.0]
    speed = st.selectbox(
        "Speed",
        options=speed_opts,
        index=speed_opts.index(st.session_state.speed),
        format_func=lambda s: f"{s:g}×",
        disabled=bool(st.session_state.playing),
    )
    st.session_state.speed = float(speed)
with pb_cols[4]:
    stride_opts = [1, 2, 4, 6, 8, 12]
    stride = st.selectbox(
        "Stride (min/frame)",
        options=stride_opts,
        index=stride_opts.index(st.session_state.stride),
        format_func=lambda n: f"{n} min",
        disabled=bool(st.session_state.playing),
    )
    st.session_state.stride = int(stride)
with pb_cols[5]:
    map_compare = st.radio(
        "Map view",
        options=["Solhelm armed", "Do Nothing"],
        horizontal=True,
        key="map_compare_mode",
    )
with pb_cols[6]:
    st.write("")
    show_naive = st.checkbox("Show Naive trace", value=False, key="chk_show_naive")

# Native timezone-naive UTC datetime scrubber (generation-keyed so browser never sends stale value after Stop)
win_start_dt = timestamp_to_naive_utc(df["ts"].iloc[win_start])
win_end_dt = timestamp_to_naive_utc(df["ts"].iloc[win_end])
cur_dt = timestamp_to_naive_utc(df["ts"].iloc[st.session_state.t_idx])
slider_key = f"replay_time_utc_{st.session_state.slider_gen}"
if slider_key not in st.session_state:
    st.session_state[slider_key] = cur_dt


def _on_scrubber_change() -> None:
    if not st.session_state.playing and slider_key in st.session_state:
        st.session_state.t_idx = naive_utc_to_index(
            st.session_state[slider_key], df["ts"], win_start, win_end
        )


sc_l, sc_r = st.columns([3.8, 1.2])
with sc_l:
    st.slider(
        "Replay time (UTC)",
        min_value=win_start_dt,
        max_value=win_end_dt,
        step=timedelta(minutes=1),
        format="MM-DD HH:mm",
        key=slider_key,
        disabled=bool(st.session_state.playing),
        on_change=_on_scrubber_change,
    )
with sc_r:
    # Browser-safe default pacing: tick_s=0.75 s at speed=1.0, stride=12 min -> ~25 s wall-clock, zero frame queueing
    tick_s = max(0.35, 0.75 / float(st.session_state.speed))
    n_win_min = win_end - win_start + 1
    est_replay_s = (n_win_min / st.session_state.stride) * tick_s
    st.caption(
        f"Window: `{n_win_min} min` • Tick: `{tick_s:.2f} s`  \n"
        f"Stride: `{st.session_state.stride} min/fr` • Est. timer: `~{est_replay_s:.1f} s`"
    )


def _render_ledger_card(title: str, cum: dict[str, Any], full: dict[str, Any], highlight: bool = False) -> str:
    cls = "ledger-card ledger-card-solhelm" if highlight else "ledger-card"
    rows = [
        ("Peak |I_eff| (A/ph)", f"{cum['peak_ieff_a_phase']:.2f}" if cum["peak_ieff_a_phase"] is not None else "NaN", f"{full['peak_ieff_a_phase']:.2f}" if full["peak_ieff_a_phase"] is not None else "NaN"),
        ("Min ≥ 75 A/ph", f"{cum['min_ge_75a']}", f"{full['min_ge_75a']}"),
        ("Min ≥ 25 A/ph", f"{cum['min_ge_25a']}", f"{full['min_ge_25a']}"),
        ("V_min (p.u.)", f"{cum['v_min_pu']:.6f}" if cum["v_min_pu"] is not None else "NaN", f"{full['v_min_pu']:.6f}" if full["v_min_pu"] is not None else "NaN"),
        ("Min < 0.92 p.u.", f"{cum['min_lt_0.92']}", f"{full['min_lt_0.92']}"),
        ("Switches (nh=5)", f"{cum['switches']}", f"{full['switches']}"),
        ("FA switches", f"{cum['fa_switches']}", f"{full['fa_switches']}"),
        ("Armed duty %", f"{cum['armed_duty_pct']:.2f}%", f"{full['armed_duty_pct']:.2f}%"),
    ]
    body = "".join(
        f'<div class="ledger-row"><span class="ledger-lbl">{lbl}</span>'
        f'<span><span class="ledger-val">{cv}</span><span class="ledger-sep">/</span>'
        f'<span class="ledger-val-full">{fv}</span></span></div>'
        for lbl, cv, fv in rows
    )
    return (
        f'<div class="{cls}">'
        f'<div class="ledger-head">{title}</div>'
        f'<div class="ledger-colhdr"><span>Metric</span><span>to t / full storm</span></div>'
        f'{body}</div>'
    )


# ---------------------------------------------------------------------------
# Official Streamlit streaming-fragment pattern:
# run_every = tick_s when playing=True, run_every = None when playing=False.
# Zero interactive widgets inside the fragment!
# ---------------------------------------------------------------------------
run_every_val = tick_s if st.session_state.playing else None


@st.fragment(run_every=run_every_val)
def _replay_panels() -> None:
    if st.session_state.playing:
        if st.session_state.get("just_started_play", False):
            st.session_state.just_started_play = False
        else:
            nxt = int(st.session_state.t_idx) + int(st.session_state.stride)
            if nxt >= win_end:
                st.session_state.t_idx = win_end
                st.session_state.playing = False
                st.session_state.just_started_play = False
                _bump_slider_gen()
                st.rerun(scope="app")
            else:
                st.session_state.t_idx = nxt

    t_idx = int(np.clip(st.session_state.t_idx, win_start, win_end))
    ts_cur = df["ts"].iloc[t_idx]
    ts_str = str(df["timestamp_utc"].iloc[t_idx])
    clock_str = format_utc_clock(ts_cur)

    reg_s, reg_bg = format_regime_label(df["regime"].iloc[t_idx])
    sol_armed_at_t = bool(df["blocker_state_solhelm"].iloc[t_idx] == 1)
    map_info = format_map_title_and_pill(sel_fleet, map_compare, sol_armed_at_t)
    nh_active = bool(df["nan_hold_active"].iloc[t_idx] == 1)
    nh_badge = '<span class="regime-pill" style="background:#7C3AED;">NaN-HOLD</span>' if nh_active else ""

    st.markdown(
        f'<div data-testid="replay-clock" style="font-size:0.90rem;margin-bottom:0.12rem;">'
        f'<b>t = {clock_str}</b>'
        f'<span class="regime-pill" style="background:{reg_bg};">{reg_s}</span>'
        f'<span class="regime-pill" style="background:{map_info["pill_bg"]};">{map_info["pill_text"]}</span>'
        f'{nh_badge}'
        f'</div>',
        unsafe_allow_html=True,
    )
    prog_frac = float((t_idx - win_start) / max(1, win_end - win_start))
    st.progress(max(0.0, min(1.0, prog_frac)))

    # Row 1: Left forecast + Bz/v_sw | Right schematic case24 map (constant keys, no extra wrapper containers)
    r1_l, r1_r = st.columns([1.35, 1.0])
    with r1_l:
        base_fc = cached_base_forecast_dict(file_path, sel_thr, win_start, win_end, height=435)
        fc_title = f"Geoelectric Field |E| & Causal 30-min Upper Bounds   •   Regime at t: {reg_s}"
        st.plotly_chart(
            _move_cursor_shapes(base_fc, ts_str, new_ann0=fc_title),
            key="chart_forecast",
            width="stretch",
            config={"displayModeBar": False},
        )

    with r1_r:
        v_idx, g_idx = cached_peak_maps()
        use_armed = bool(map_info["use_armed"])
        armed_flag = 1 if use_armed else 0
        key = (float(sel_config[0]), int(sel_config[1]), str(sel_fleet), armed_flag, ts_str)
        in_peak_map_win = (sel_storm == PEAK_MAP_STORM) and (PEAK_MAP_START <= ts_cur <= PEAK_MAP_END)
        bus_v = v_idx.get(key) if in_peak_map_win else None
        bus_g = g_idx.get(key) if in_peak_map_win else None

        agg_v = float(df["v_min_solhelm"].iloc[t_idx]) if use_armed else float(df["v_min_unblocked"].iloc[t_idx])
        agg_i = float(df["max_ieff_solhelm"].iloc[t_idx]) if use_armed else float(df["max_ieff_unblocked"].iloc[t_idx])
        note = None
        if not in_peak_map_win:
            note = "per-bus states available for DST0429 01:30–03:00 UTC only"
        elif bus_v is None:
            note = f"per-bus state not available for armed={armed_flag} at {ts_str}"

        fig_map = build_grid_map_figure(
            topology=topology,
            fleet_id=sel_fleet,
            armed=use_armed,
            split=sel_config[1],
            compare_label=map_compare,
            bus_volt_rows=bus_v,
            bus_gic_rows=bus_g,
            aggregate_v_min=agg_v,
            aggregate_max_ieff=agg_i,
            unavailable_note=note,
            title_override=map_info["title"],
            height=435,
        )
        st.plotly_chart(
            fig_map,
            key="chart_grid_map",
            width="stretch",
            config={"displayModeBar": False},
        )

    # Row 2: Synchronized V_min(t) & max |I_eff|(t) (constant key!)
    base_vg = cached_base_vg_dict(file_path, win_start, win_end, show_naive=show_naive, height=300)
    st.plotly_chart(
        _move_cursor_shapes(base_vg, ts_str),
        key="chart_voltage_gic",
        width="stretch",
        config={"displayModeBar": False},
    )

    # Cumulative-to-t ledger (single HTML grid to minimize fragment DOM churn; exact dispatcher output)
    cum_ledger = compute_ledger_from_df(df, y_target, sel_thr, end_idx=t_idx + 1)
    cards_html = "".join(
        _render_ledger_card(
            POLICY_LABELS[pkey],
            cum_ledger[pkey],
            full_ledger[pkey],
            highlight=(pkey == "solhelm_mond95"),
        )
        for pkey in POLICY_KEYS
    )
    st.markdown(f'<div class="ledger-grid">{cards_html}</div>', unsafe_allow_html=True)


_replay_panels()

st.markdown("---")

# ---------------------------------------------------------------------------
# Manual selectors (availability-constrained; kept below hero fold for clean 1080p)
# ---------------------------------------------------------------------------
with st.expander("Manual selection (storm / config / fleet / threshold / window)", expanded=False):
    m_cols = st.columns([1.8, 1.35, 1.75, 1.0, 0.95])
    storm_options = sorted(avail["storm_id"].unique().tolist(), reverse=True)
    with m_cols[0]:
        new_storm = st.selectbox(
            "Storm",
            options=storm_options,
            index=storm_options.index(sel_storm),
            format_func=lambda s: STORM_LABELS.get(s, s),
            key="man_storm",
        )
    av_ms = avail[avail["storm_id"] == new_storm]
    cfg_options = sorted({(float(r.k_ref), int(r.split)) for r in av_ms.itertuples()}, reverse=True)
    cur_cfg_idx = cfg_options.index(sel_config) if sel_config in cfg_options else 0
    with m_cols[1]:
        new_config = st.selectbox(
            "Grid Config",
            options=cfg_options,
            index=cur_cfg_idx,
            format_func=lambda c: f"k_ref={c[0]:.2f}, split={'on' if c[1] == 1 else 'off'} ({'central' if c[1] == 1 else 'stress'})",
            key="man_cfg",
        )
    av_msc = av_ms[(av_ms["k_ref"] == new_config[0]) & (av_ms["split"] == new_config[1])]
    fleet_order = [f for f in ("T3", "T2", "K3", "K2") if f in set(av_msc["fleet_id"])]
    cur_fl_idx = fleet_order.index(sel_fleet) if sel_fleet in fleet_order else 0
    with m_cols[2]:
        new_fleet = st.selectbox(
            "Blocker Fleet (case24 bus #)",
            options=fleet_order,
            index=cur_fl_idx,
            format_func=lambda f: FLEET_DESCRIPTIONS.get(f, fleet_map[f]["label"]),
            key="man_fleet",
        )
    av_mscf = av_msc[av_msc["fleet_id"] == new_fleet]
    thr_options = sorted(av_mscf["threshold_vkm"].unique().tolist())
    cur_th_idx = thr_options.index(sel_thr) if sel_thr in thr_options else 0
    with m_cols[3]:
        new_thr = st.selectbox(
            "Threshold (V/km)",
            options=thr_options,
            index=cur_th_idx,
            format_func=lambda t: f"{t:.3f}",
            key="man_thr",
        )
    with m_cols[4]:
        new_win = st.radio(
            "Window",
            options=["Peak", "Full Storm"],
            index=0 if win_mode == "Peak" else 1,
            horizontal=True,
            key="man_win",
        )
    if st.button("Apply manual selection", key="btn_apply_manual"):
        st.session_state.sel_storm = new_storm
        st.session_state.sel_config = new_config
        st.session_state.sel_fleet = new_fleet
        st.session_state.sel_thr = new_thr
        st.session_state.win_mode = new_win
        st.session_state.playing = False
        st.session_state.just_started_play = False
        st.session_state.t_idx = None
        _bump_slider_gen()
        st.rerun()

# ---------------------------------------------------------------------------
# Full results expander (complete summary_nh5.json table)
# ---------------------------------------------------------------------------
with st.expander("Full results — all storm × config × fleet × threshold × policy runs (summary_nh5.json)"):
    st.info(
        "Presets were selected after results were known; this table is the complete set. "
        "It includes cases where Solhelm is not best — for example, DST0429 T3 at 2.086 V/km "
        "(Naive peak 26.28 A/ph vs Solhelm 33.63 A/ph, and Solhelm's higher armed duty of 23.55% vs 13.90%)."
    )
    full_df = cached_full_results_df()
    st.dataframe(full_df, width="stretch", hide_index=True, height=400)

# ---------------------------------------------------------------------------
# Provenance, limitations & acknowledgments drawer
# ---------------------------------------------------------------------------
with st.expander("Provenance, Limitations & Acknowledgments"):
    ps = cached_provenance_summary()
    fe = ps["frozen_eval"]
    h30_cov = fe["h30"]["coverage"]
    lt_v2 = ps["leadtime_v2"]["lead_times"]

    st.markdown("#### Key Benchmark Results (locked v1.1.4 Primary Test & v1.1.5 diagnostics)")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"""
- **v1.1.4 Primary Test (2017–2025):** `{fe['n_test_pass']} PASS / {fe['n_test_fail']} FAIL` (strict `v_sw >= 85%` floor).
- **H=30 Mondrian Log-Space CQR q95 (Primary):** `{h30_cov['mondrian_logcqr_q95_PRIMARY']['marginal_pct']:.2f}%` marginal coverage, **`{h30_cov['mondrian_logcqr_q95_PRIMARY']['tail_ge_2086_pct']:.2f}%` tail** (`Y >= 2.086 V/km`, `{fe['h30']['n_tail_ge_2086']}` rows across **`{fe['h30']['n_tail_storms']}` storms**).
- **Post-July-2024 ACE plasma outage:** `AC_H0_SWE` ended `2024-07-09` and `DSCOVR_H1_FC` ended `2019-06-27`, leaving only `WI_H1_SWE` (`~100.55 s` cadence), which excluded all 14 post-July-2024 events including **Oct 2024 (`DST0436`)**.
- **Synthetic test grid:** All voltages and GICs are computed on synthetic `case24_ieee_rts` with `k_ref` / shared-HV-bus split assumptions. Counterfactuals are a **what-if analysis in this synthetic test grid**, not a utility operations claim.
- **Provisional Holdout:** Events with onset `>= 2025-12-21T19:18:05Z` remain **SEALED** (zero downloads, zero reads, not referenced in this app).
            """
        )
    with c2:
        lt_rows = [
            {
                "Threshold (V/km)": v["threshold_vkm"],
                "Crossing UTC": v["new_v2"]["t_cross_utc"],
                "Lead time v2 (min)": "missed" if v["new_v2"]["lead_min"] is None else f"{v['new_v2']['lead_min']:.1f}",
                "Relation": v["new_v2"]["relation"],
            }
            for v in lt_v2.values()
        ]
        st.markdown("**DST0429 (May 2024 Gannon) Lead Times — v2 (non-chaining):**")
        st.dataframe(pd.DataFrame(lt_rows), width="stretch", hide_index=True)

    st.markdown("#### SHA-256 Artifact Provenance (verified against `data/raw/MANIFEST.json`)")
    st.dataframe(pd.DataFrame(prov_rows), width="stretch", hide_index=True, height=260)

    st.markdown(
        """
#### Acknowledgments
- **SuperMAG** magnetometer data (`OTT`): Gjerloev, J. W. (2012), *The SuperMAG data processing technique*, J. Geophys. Res., 117, A09213, doi:10.1029/2012JA017683.
- **WDC for Geomagnetism, Kyoto** Dst index: Nose, M., Iyemori, T., Sugiura, M., Kamei, T. (2015), *Geomagnetic Dst index*, doi:10.17593/14515-74000.
- **NASA CDAWeb** for unshifted L1 solar-wind telemetry (ACE MAG/SWEPAM, DSCOVR MAG/FC, Wind MFI/SWE/OR_PRE).
        """
    )
