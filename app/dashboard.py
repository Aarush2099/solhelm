"""Solhelm Read-Only Storm Replay Dashboard (Phase 5B).

Launch:
    streamlit run app/dashboard.py

Strictly read-only: zero model changes, zero power-flow re-solving, zero writes to artifacts.
Provisional Holdout events are never referenced, listed, or loaded.
"""

from __future__ import annotations

import sys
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
    get_case24_topology,
    load_peak_bus_maps,
    load_provenance_summary,
    load_replay_df,
    load_summary_nh5,
    load_target_y,
    verify_manifest_artifacts,
    window_bounds,
)

st.set_page_config(
    page_title="Solhelm — Storm Replay Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Dark high-contrast styling
st.markdown(
    f"""
    <style>
      .stApp {{ background-color: {BG_COLOR}; color: {TEXT_COLOR}; }}
      .block-container {{ padding-top: 1.1rem; padding-bottom: 1.5rem; max-width: 1520px; }}
      .solhelm-banner {{
        background: linear-gradient(90deg, rgba(17,24,39,0.98) 0%, rgba(15,23,42,0.96) 100%);
        border: 1px solid rgba(34,211,238,0.22);
        border-radius: 10px;
        padding: 0.7rem 1.05rem;
        margin-bottom: 0.65rem;
      }}
      .solhelm-title {{ font-size: 1.38rem; font-weight: 700; color: #F8FAFC; margin: 0; }}
      .solhelm-sub {{ font-size: 0.82rem; color: #94A3B8; margin-top: 0.15rem; }}
      .solhelm-story {{
        background: {CARD_BG};
        border-left: 3px solid #22D3EE;
        border-radius: 6px;
        padding: 0.45rem 0.8rem;
        font-size: 0.82rem;
        color: #CBD5E1;
        margin: 0.35rem 0 0.6rem 0;
      }}
      .ledger-card {{
        background: {CARD_BG};
        border: 1px solid rgba(148,163,184,0.18);
        border-radius: 8px;
        padding: 0.65rem 0.8rem;
      }}
      .ledger-card-solhelm {{
        border-color: rgba(34,211,238,0.55);
        box-shadow: 0 0 12px rgba(34,211,238,0.08);
      }}
      .ledger-head {{
        font-size: 0.86rem; font-weight: 700; margin-bottom: 0.35rem; color: #F8FAFC;
      }}
      .ledger-row {{
        display: flex; justify-content: space-between; font-size: 0.77rem;
        padding: 0.12rem 0; border-bottom: 1px solid rgba(148,163,184,0.08);
      }}
      .ledger-lbl {{ color: #94A3B8; }}
      .ledger-val {{ color: #E2E8F0; font-variant-numeric: tabular-nums; font-weight: 600; }}
      .ledger-val-muted {{ color: #64748B; font-variant-numeric: tabular-nums; }}
      .regime-pill {{
        display: inline-block; padding: 0.14rem 0.55rem; border-radius: 999px;
        font-size: 0.74rem; font-weight: 600; margin-left: 0.5rem;
      }}
      div[data-testid="stButton"] button {{
        border-radius: 6px; font-size: 0.80rem; padding: 0.30rem 0.65rem;
      }}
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


@st.cache_data(show_spinner=False)
def cached_replay(file_path: str) -> pd.DataFrame:
    return load_replay_df(file_path)


@st.cache_data(show_spinner=False)
def cached_targets(storm_id: str, file_path: str) -> np.ndarray:
    df = load_replay_df(file_path)
    return load_target_y(storm_id, df["timestamp_utc"])


@st.cache_data(show_spinner=False)
def cached_peak_maps() -> tuple[dict[tuple[float, int, str, int, str], pd.DataFrame], dict[tuple[float, int, str, int, str], pd.DataFrame]]:
    vdf, gdf = load_peak_bus_maps()
    v_idx: dict[tuple[float, int, str, int, str], pd.DataFrame] = {}
    g_idx: dict[tuple[float, int, str, int, str], pd.DataFrame] = {}
    # Deduplicate across policy since physical grid state depends solely on (k_ref, split, fleet_id, armed, timestamp_utc)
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


@st.cache_data(show_spinner=False)
def cached_base_forecast_dict(file_path: str, threshold_vkm: float, win_start: int, win_end: int, height: int = 510) -> dict[str, Any]:
    df_ = cached_replay(file_path)
    return build_forecast_figure(df_, threshold_vkm, win_start, win_start, win_end, height=height).to_dict()


@st.cache_data(show_spinner=False)
def cached_base_vg_dict(file_path: str, win_start: int, win_end: int, show_naive: bool, height: int = 320) -> dict[str, Any]:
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
    df = cached_replay(file_path)
    y_arr = cached_targets(storm_id, file_path)
    return compute_ledger_from_df(df, y_arr, threshold_vkm, end_idx=None)


# ---------------------------------------------------------------------------
# Header + SHA-256 verification banner
# ---------------------------------------------------------------------------
prov_rows = cached_provenance()
bad_prov = [r for r in prov_rows if not r["verified"]]

st.markdown(
    """
    <div class="solhelm-banner">
      <div class="solhelm-title">Solhelm — Storm Replay Dashboard</div>
      <div class="solhelm-sub">
        Read-only replay of frozen v1.1.4 H=30 forecasts &amp; v1.1.6 (nan_hold=5) closed-loop dispatch on synthetic
        <code>case24_ieee_rts</code> &bull; Zero re-solving &bull; Provisional holdout sealed
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if bad_prov:
    st.error(
        f"SHA-256 VERIFICATION FAILED on {len(bad_prov)} / {len(prov_rows)} artifact(s) against "
        "`data/raw/MANIFEST.json`. Do not trust displayed results until resolved:\n"
        + "\n".join(f"- `{r['file']}` (expected `{r['expected_sha256']}`, got `{r['sha256']}`)" for r in bad_prov[:10])
    )
else:
    st.caption(f"✓ SHA-256 verified for {len(prov_rows)}/{len(prov_rows)} manifest artifacts (v1.1.4 / v1.1.5 / v1.1.6).")

avail = cached_availability()
if avail.empty:
    st.error("No `*_nh5.csv` artifacts found under `data/raw/demo/`. Generate Phase 5A.2 artifacts locally before launching.")
    st.stop()

topology = cached_topology()
fleet_map = topology["fleet_mapping"]

# ---------------------------------------------------------------------------
# Session state initialization (default = Preset 0: Gannon G5 Hero)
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
    st.session_state.speed = 1.0
    st.session_state.stride = 4
    st.session_state.cursor_idx = None
    st.session_state.last_key = None


def _apply_preset(preset) -> None:
    st.session_state.active_preset = preset.preset_id
    st.session_state.sel_storm = preset.storm_id
    st.session_state.sel_config = (preset.k_ref, preset.split)
    st.session_state.sel_fleet = preset.fleet_id
    st.session_state.sel_thr = preset.threshold_vkm
    st.session_state.win_mode = "Peak"
    st.session_state.playing = False
    st.session_state.cursor_idx = None


# ---------------------------------------------------------------------------
# Control bar: 4 presets + availability-constrained manual selectors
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

m_cols = st.columns([1.8, 1.35, 1.75, 1.0, 0.9])

storm_options = sorted(avail["storm_id"].unique().tolist(), reverse=True)
if st.session_state.sel_storm not in storm_options:
    st.session_state.sel_storm = storm_options[0]
with m_cols[0]:
    sel_storm = st.selectbox(
        "Storm",
        options=storm_options,
        index=storm_options.index(st.session_state.sel_storm),
        format_func=lambda s: STORM_LABELS.get(s, s),
    )

av_s = avail[avail["storm_id"] == sel_storm]
cfg_options = sorted({(float(r.k_ref), int(r.split)) for r in av_s.itertuples()}, reverse=True)
if st.session_state.sel_config not in cfg_options:
    st.session_state.sel_config = cfg_options[0]
with m_cols[1]:
    sel_config = st.selectbox(
        "Grid Config",
        options=cfg_options,
        index=cfg_options.index(st.session_state.sel_config),
        format_func=lambda c: f"k_ref={c[0]:.2f}, split={'on' if c[1] == 1 else 'off'} ({'central' if c[1] == 1 else 'stress'})",
    )

av_sc = av_s[(av_s["k_ref"] == sel_config[0]) & (av_s["split"] == sel_config[1])]
fleet_order = [f for f in ("T3", "T2", "K3", "K2") if f in set(av_sc["fleet_id"])]
if st.session_state.sel_fleet not in fleet_order:
    st.session_state.sel_fleet = fleet_order[0]
with m_cols[2]:
    sel_fleet = st.selectbox(
        "Blocker Fleet (case24 bus #)",
        options=fleet_order,
        index=fleet_order.index(st.session_state.sel_fleet),
        format_func=lambda f: FLEET_DESCRIPTIONS.get(f, fleet_map[f]["label"]),
    )

av_scf = av_sc[av_sc["fleet_id"] == sel_fleet]
thr_options = sorted(av_scf["threshold_vkm"].unique().tolist())
if st.session_state.sel_thr not in thr_options:
    st.session_state.sel_thr = thr_options[0]
with m_cols[3]:
    sel_thr = st.selectbox(
        "Threshold (V/km)",
        options=thr_options,
        index=thr_options.index(st.session_state.sel_thr),
        format_func=lambda t: f"{t:.3f}",
    )

with m_cols[4]:
    win_mode = st.radio(
        "Window",
        options=["Peak", "Full Storm"],
        index=0 if st.session_state.win_mode == "Peak" else 1,
        horizontal=True,
    )

# Detect manual change away from preset
st.session_state.sel_storm = sel_storm
st.session_state.sel_config = sel_config
st.session_state.sel_fleet = sel_fleet
st.session_state.sel_thr = sel_thr
st.session_state.win_mode = win_mode

matched_preset = next(
    (
        p for p in PRESETS
        if p.storm_id == sel_storm and p.k_ref == sel_config[0] and p.split == sel_config[1]
        and p.fleet_id == sel_fleet and abs(p.threshold_vkm - sel_thr) < 1e-6
    ),
    None,
)
st.session_state.active_preset = matched_preset.preset_id if matched_preset else None

if matched_preset:
    st.markdown(f'<div class="solhelm-story"><b>{matched_preset.label}:</b> {matched_preset.short_story}</div>', unsafe_allow_html=True)
else:
    st.markdown(
        f'<div class="solhelm-story">Manual view: <b>{sel_storm}</b> &bull; k_ref={sel_config[0]:.2f}, '
        f'split={"on" if sel_config[1] == 1 else "off"} &bull; {fleet_map[sel_fleet]["label"]} &bull; '
        f'threshold {sel_thr:.3f} V/km (synthetic test grid).</div>',
        unsafe_allow_html=True,
    )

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
if st.session_state.last_key != combo_key or st.session_state.cursor_idx is None:
    # Default landing frame: peak |E| minute inside the active window (so hero screenshot shows the drama immediately)
    peak_local = int(np.nanargmax(df["e_mag_vkm"].iloc[win_start : win_end + 1].to_numpy()))
    st.session_state.cursor_idx = win_start + peak_local
    st.session_state.last_key = combo_key
    st.session_state.playing = False

# Playback & view controls (outside fragment so they don't reset on tick)
pb_cols = st.columns([0.75, 0.75, 0.85, 1.0, 1.0, 1.25, 1.1])
with pb_cols[0]:
    if st.button("▶ Play" if not st.session_state.playing else "⏸ Pause", width="stretch"):
        if not st.session_state.playing and st.session_state.cursor_idx >= win_end:
            st.session_state.cursor_idx = win_start
        st.session_state.playing = not st.session_state.playing
        st.rerun()
with pb_cols[1]:
    if st.button("⏮ Start", width="stretch"):
        st.session_state.playing = False
        st.session_state.cursor_idx = win_start
        st.rerun()
with pb_cols[2]:
    if st.button("⚡ Peak |E|", width="stretch"):
        st.session_state.playing = False
        pk_local = int(np.nanargmax(df["e_mag_vkm"].iloc[win_start : win_end + 1].to_numpy()))
        st.session_state.cursor_idx = win_start + pk_local
        st.rerun()
with pb_cols[3]:
    speed = st.selectbox("Speed", options=[0.5, 1.0, 2.0, 4.0], index=[0.5, 1.0, 2.0, 4.0].index(st.session_state.speed), format_func=lambda s: f"{s:g}×", label_visibility="collapsed")
    st.session_state.speed = float(speed)
with pb_cols[4]:
    stride = st.selectbox("Stride", options=[1, 2, 4, 10], index=[1, 2, 4, 10].index(st.session_state.stride), format_func=lambda n: f"Stride: {n} min/fr", label_visibility="collapsed")
    st.session_state.stride = int(stride)
with pb_cols[5]:
    map_compare = st.radio("Map state", options=["Solhelm armed", "Do Nothing"], horizontal=True, label_visibility="collapsed")
with pb_cols[6]:
    show_naive = st.checkbox("Show Naive trace", value=False)

# Compute tick interval so default (speed=1.0, stride=4) replays Gannon 390-min peak in ~25s
base_tick_s = 0.25
tick_interval = max(0.10, base_tick_s / float(st.session_state.speed))
n_win_min = win_end - win_start + 1
est_replay_s = (n_win_min / st.session_state.stride) * tick_interval
st.caption(
    f"Window: `{df['timestamp_utc'].iloc[win_start]}` → `{df['timestamp_utc'].iloc[win_end]}` ({n_win_min} min)  •  "
    f"Stride: `{st.session_state.stride} min/frame`  •  Est. replay: `~{est_replay_s:.1f} s`  •  "
    f"Playback: `@st.fragment(run_every=...)`"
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
        f'<span><span class="ledger-val">{cv}</span> <span class="ledger-val-muted">/ {fv}</span></span></div>'
        for lbl, cv, fv in rows
    )
    return (
        f'<div class="{cls}">'
        f'<div class="ledger-head">{title}</div>'
        f'<div class="ledger-row" style="font-size:0.69rem;color:#64748B;"><span>Metric</span><span>to t / full storm</span></div>'
        f'{body}</div>'
    )


def _on_scrubber_change() -> None:
    st.session_state.cursor_idx = int(st.session_state.replay_scrubber)
    st.session_state.playing = False


def _draw_animated_panels(advance: bool = False) -> None:
    if advance and st.session_state.playing:
        nxt = int(st.session_state.cursor_idx) + int(st.session_state.stride)
        if nxt >= win_end:
            st.session_state.cursor_idx = win_end
            st.session_state.playing = False
        else:
            st.session_state.cursor_idx = nxt

    # Scrubber synchronized with session state (set key BEFORE widget instantiation)
    t_idx = int(np.clip(st.session_state.cursor_idx, win_start, win_end))
    st.session_state.cursor_idx = t_idx
    st.session_state.replay_scrubber = t_idx
    st.slider(
        "Replay minute",
        min_value=int(win_start),
        max_value=int(win_end),
        step=1,
        format="%d",
        label_visibility="collapsed",
        key="replay_scrubber",
        on_change=_on_scrubber_change,
    )

    ts_cur = df["ts"].iloc[t_idx]
    ts_str = str(df["timestamp_utc"].iloc[t_idx])
    reg = df["regime"].iloc[t_idx]
    reg_s = "Gap / NaN" if pd.isna(reg) else str(reg)
    reg_bg = "#DC2626" if "R2" in reg_s else ("#D97706" if "R1" in reg_s else "#334155")
    sol_armed = bool(df["blocker_state_solhelm"].iloc[t_idx] == 1)
    arm_txt = "SOLHELM ARMED" if sol_armed else "SOLHELM DISARMED"
    arm_bg = "#0891B2" if sol_armed else "#334155"
    nh_active = bool(df["nan_hold_active"].iloc[t_idx] == 1)
    nh_badge = '<span class="regime-pill" style="background:#7C3AED;color:#F8FAFC;">NaN-HOLD</span>' if nh_active else ""

    st.markdown(
        f'<div style="font-size:0.86rem;margin-bottom:0.35rem;">'
        f'<b>t = {ts_str}</b>'
        f'<span class="regime-pill" style="background:{reg_bg};color:#F8FAFC;">{reg_s}</span>'
        f'<span class="regime-pill" style="background:{arm_bg};color:#F8FAFC;">{arm_txt}</span>'
        f'{nh_badge}'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Row 1: Left forecast + Bz/v_sw | Right schematic case24 map
    r1_l, r1_r = st.columns([1.35, 1.0])
    with r1_l:
        base_fc = cached_base_forecast_dict(file_path, sel_thr, win_start, win_end, height=510)
        fc_title = f"Geoelectric Field |E| & Causal 30-min Upper Bounds   •   Regime at t: {reg_s}"
        st.plotly_chart(_move_cursor_shapes(base_fc, ts_str, new_ann0=fc_title), width="stretch", config={"displayModeBar": False})

    with r1_r:
        v_idx, g_idx = cached_peak_maps()
        use_armed = (map_compare == "Solhelm armed") and sol_armed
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
            height=510,
        )
        st.plotly_chart(fig_map, width="stretch", config={"displayModeBar": False})

    # Row 2: Synchronized V_min(t) & max |I_eff|(t)
    base_vg = cached_base_vg_dict(file_path, win_start, win_end, show_naive=show_naive, height=320)
    st.plotly_chart(_move_cursor_shapes(base_vg, ts_str), width="stretch", config={"displayModeBar": False})

    # Cumulative-to-t ledger using the exact dispatcher function (reproduces summary_nh5.json at t=end)
    cum_ledger = compute_ledger_from_df(df, y_target, sel_thr, end_idx=t_idx + 1)
    l_cols = st.columns(4)
    for col, pkey in zip(l_cols, POLICY_KEYS):
        with col:
            st.markdown(
                _render_ledger_card(
                    POLICY_LABELS[pkey],
                    cum_ledger[pkey],
                    full_ledger[pkey],
                    highlight=(pkey == "solhelm_mond95"),
                ),
                unsafe_allow_html=True,
            )

    if advance and not st.session_state.playing:
        st.rerun()


if st.session_state.playing:
    @st.fragment(run_every=tick_interval)
    def _animated_fragment() -> None:
        _draw_animated_panels(advance=True)

    _animated_fragment()
else:
    _draw_animated_panels(advance=False)

st.markdown("---")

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
