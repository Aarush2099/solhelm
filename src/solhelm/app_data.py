"""Read-only data loading, SHA-256 provenance verification, ledger reuse, and Plotly builders.

Phase 5B (Storm Replay Dashboard). Hard guardrails:
  - Strictly read-only: never writes to v1.1.4 / v1.1.5 / v1.1.6 artifacts.
  - Zero power-flow re-solving and zero model inference.
  - Provisional Holdout events (DST0445, DST0446, DST0447) are NEVER referenced, listed, or loaded.
  - No interpolation or fabrication: NaN values stay visible gaps (`connectgaps=False`).
  - Uses 0-based pandapower bus indices internally, 1-based IEEE RTS-24 case bus numbers in UI labels.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from solhelm.config import load_config
from solhelm.control.dispatcher import dispatch_partial_blockers
from solhelm.sim.grid_env import GridEnv

REPO_ROOT = Path(__file__).resolve().parents[2]
_DATA_DIR_ENV = os.environ.get("SOLHELM_DATA_DIR", "").strip()
DATA_RAW = Path(_DATA_DIR_ENV) if _DATA_DIR_ENV else (REPO_ROOT / "data" / "raw")
DEMO_DIR = DATA_RAW / "demo"
MANIFEST_PATH = DATA_RAW / "MANIFEST.json"
SUMMARY_PATH = DEMO_DIR / "summary_nh5.json"
PEAK_VOLT_PATH = DEMO_DIR / "DST0429_peak_bus_voltages_long_nh5.csv"
PEAK_GIC_PATH = DEMO_DIR / "DST0429_peak_substation_gic_long_nh5.csv"
FROZEN_EVAL_PATH = DATA_RAW / "test_frozen_eval.json"
EXACT_CF_PATH = DATA_RAW / "test_counterfactuals_exact_gridenv.json"
LEADTIME_V2_PATH = DATA_RAW / "test_spotlight_leadtime_v2.json"

SEALED_HOLDOUT_IDS = frozenset({"DST0445", "DST0446", "DST0447"})
PEAK_MAP_STORM = "DST0429"
PEAK_MAP_START = pd.Timestamp("2024-05-11T01:30:00Z")
PEAK_MAP_END = pd.Timestamp("2024-05-11T03:00:00Z")
NAN_HOLD_MIN = 5
D_MIN = 15

# Palette (Phase 5B dark theme)
BG_COLOR = "#0B0F19"
CARD_BG = "#111827"
GRID_LINE = "rgba(148, 163, 184, 0.14)"
TEXT_COLOR = "#E5E7EB"
MUTED_TEXT = "#94A3B8"
COLOR_OBS = "#F8FAFC"
COLOR_Q50 = "#94A3B8"
COLOR_MARG = "#F59E0B"
COLOR_SOLHELM = "#22D3EE"
COLOR_SOLHELM_BAND = "rgba(34, 211, 238, 0.16)"
COLOR_SOLHELM_SHADE = "rgba(34, 211, 238, 0.10)"
COLOR_DO_NOTHING = "#64748B"
COLOR_NAIVE = "#A78BFA"
COLOR_EMERALD = "#10B981"
COLOR_AMBER = "#F59E0B"
COLOR_CRIMSON = "#EF4444"
COLOR_NEUTRAL_BUS = "#475569"

POLICY_KEYS = ("do_nothing", "naive_e_05x", "marginal_q95", "solhelm_mond95")
POLICY_LABELS = {
    "do_nothing": "Do Nothing",
    "naive_e_05x": "Naive |E| >= 0.5x",
    "marginal_q95": "Marginal CQR q95",
    "solhelm_mond95": "Solhelm Mondrian q95",
}

# Fixed schematic IEEE RTS-24 one-line layout (230 kV top, 138 kV bottom; NOT geographic)
SCHEMATIC_RTS24_COORDS: dict[int, tuple[float, float]] = {
    # 138 kV area (lower band, y in [0.06, 0.36])
    1: (0.16, 0.18),
    2: (0.34, 0.18),
    3: (0.10, 0.36),
    4: (0.34, 0.36),
    5: (0.48, 0.07),
    6: (0.64, 0.07),
    7: (0.91, 0.12),
    8: (0.81, 0.25),
    9: (0.54, 0.36),
    10: (0.70, 0.36),
    # 230 kV area (upper band, y in [0.55, 0.96])
    11: (0.54, 0.55),
    12: (0.70, 0.55),
    13: (0.88, 0.61),
    14: (0.34, 0.55),
    15: (0.16, 0.72),
    16: (0.34, 0.72),
    17: (0.34, 0.87),
    18: (0.24, 0.87),
    19: (0.52, 0.75),
    20: (0.69, 0.75),
    21: (0.10, 0.87),
    22: (0.22, 0.96),
    23: (0.86, 0.76),
    24: (0.10, 0.55),
}

STORM_LABELS = {
    "DST0429": "DST0429 — May 2024 Gannon (G5, peak 7.78 V/km)",
    "DST0423": "DST0423 — Apr 2023 (G4, peak 5.22 V/km)",
    "DST0422": "DST0422 — Mar 2023 Control (peak 1.82 V/km)",
}

STORM_PEAK_WINDOWS = {
    "DST0429": ("2024-05-10T21:00:00Z", "2024-05-11T03:30:00Z"),
    "DST0423": ("2023-04-24T00:00:00Z", "2023-04-24T06:30:00Z"),
    "DST0422": ("2023-03-23T23:00:00Z", "2023-03-24T05:30:00Z"),
}

FLEET_DESCRIPTIONS = {
    "T3": "T3 — HV Trafo Buses (case 24, 11, 12)",
    "T2": "T2 — Top 2 HV Trafo Buses (case 24, 11)",
    "K3": "K3 — Naive Top-3 Substation |GIC| (case 21, 16, 18)",
    "K2": "K2 — Naive Top-2 Substation |GIC| (case 21, 16)",
}


@dataclass(frozen=True)
class Preset:
    preset_id: str
    label: str
    short_story: str
    storm_id: str
    k_ref: float
    split: int
    fleet_id: str
    threshold_vkm: float


PRESETS: tuple[Preset, ...] = (
    Preset(
        preset_id="gannon_hero",
        label="Gannon G5 Hero",
        short_story=(
            "DST0429 (May 2024 Gannon), stress config (k_ref=1.18, split=off), T3 fleet (case 24, 11, 12), "
            "Tier 1 (3.848 V/km). In this synthetic test grid, Solhelm reduces peak |I_eff| from 105.75 to "
            "59.40 A/ph and eliminates <0.92 p.u. minutes (2 → 0), with 0 min >= 75 A/ph."
        ),
        storm_id="DST0429",
        k_ref=1.18,
        split=0,
        fleet_id="T3",
        threshold_vkm=3.848,
    ),
    Preset(
        preset_id="marginal_fails",
        label="Why Marginal CQR Fails",
        short_story=(
            "DST0429, stress config (k_ref=1.18, split=off), T3 fleet (case 24, 11, 12), sensitivity threshold "
            "4.300 V/km. Marginal Log-Space CQR under-covers the R2 storm tail and misses the Gannon peak "
            "(105.75 A/ph, 2 min < 0.92 p.u.), while Mondrian CQR stays armed (59.40 A/ph, 0 min < 0.92 p.u.)."
        ),
        storm_id="DST0429",
        k_ref=1.18,
        split=0,
        fleet_id="T3",
        threshold_vkm=4.300,
    ),
    Preset(
        preset_id="naive_kcl_trap",
        label="Naive Placement KCL Trap",
        short_story=(
            "DST0429, stress config (k_ref=1.18, split=off), Naive K3 fleet (case 21, 16, 18 — non-transformer buses), "
            "Tier 0 (2.086 V/km). Blocking non-transformer substations redistributes DC current onto HV transformers "
            "via KCL, slightly raising peak |I_eff| from 105.75 to 107.53 A/ph."
        ),
        storm_id="DST0429",
        k_ref=1.18,
        split=0,
        fleet_id="K3",
        threshold_vkm=2.086,
    ),
    Preset(
        preset_id="false_alarm_control",
        label="False-Alarm Control DST0422",
        short_story=(
            "DST0422 (Mar 2023), central config (k_ref=0.92, split=on), T3 fleet (case 24, 11, 12), Tier 0 (2.086 V/km). "
            "Sub-threshold control storm (peak 1.823 V/km, 0 crossings): shows honest false-alarm cost (2 engagements, "
            "0.92% duty) for all three active policies."
        ),
        storm_id="DST0422",
        k_ref=0.92,
        split=1,
        fleet_id="T3",
        threshold_vkm=2.086,
    ),
)

_DEMO_FILE_RE = re.compile(
    r"^(?P<storm>DST\d{4})_k(?P<kref>\d+\.\d{2})_split(?P<split>[01])_(?P<fleet>K2|K3|T2|T3)(?:_t(?P<tcode>\d{4}))?_nh5\.csv$"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest_artifacts(root: Path = REPO_ROOT) -> list[dict[str, Any]]:
    """Verify SHA-256 of every Phase 5B input artifact against data/raw/MANIFEST.json.

    Supports both full repository mode and lightweight HF Space bundle mode
    (`SOLHELM_DATA_DIR` set or `manifest["bundle_mode"] == "hf_space"`):
    in bundle mode, verifies hashes strictly for the bundled derived files.
    """
    data_raw_root = (
        Path(os.environ["SOLHELM_DATA_DIR"])
        if (root == REPO_ROOT and os.environ.get("SOLHELM_DATA_DIR", "").strip())
        else (root / "data" / "raw")
    )
    man_path = data_raw_root / "MANIFEST.json"
    if not man_path.exists():
        return [{
            "group": "manifest",
            "file": "data/raw/MANIFEST.json",
            "expected_sha256": None,
            "sha256": None,
            "bytes": 0,
            "verified": False,
        }]

    man = json.loads(man_path.read_text(encoding="utf-8"))
    checks: list[tuple[str, str, str | None]] = []

    if man.get("bundle_mode") == "hf_space":
        for entry in man.get("bundled_artifacts", []):
            checks.append((str(entry.get("group", "bundle")), str(entry["file_path"]), entry.get("sha256")))
    else:
        # Locked Test eval artifacts
        tea = man.get("test_eval_artifacts", {})
        for key in ("test_frozen_eval_json", "test_counterfactuals_exact_gridenv_json"):
            entry = tea.get(key)
            if isinstance(entry, dict) and entry.get("file_path"):
                checks.append(("v1.1.4_test_eval", entry["file_path"], entry.get("sha256")))

        # Only the 3 demo storms' replay CSVs (needed for exact y_target / fa_switches)
        for entry in tea.get("replay_csvs_h30", []):
            fp = str(entry.get("file_path", ""))
            if any(sid in fp for sid in ("DST0422", "DST0423", "DST0429")):
                checks.append(("v1.1.4_replay", fp, entry.get("sha256")))

        # Frozen models
        for entry in man.get("frozen_models", []):
            checks.append(("frozen_model", entry["file_path"], entry.get("sha256")))

        # Phase 3C offsets
        for entry in man.get("phase3c_artifacts", {}).get("files", []):
            if "phase3c_locked_offsets.json" in entry.get("file_path", ""):
                checks.append(("phase3c", entry["file_path"], entry.get("sha256")))

        # Phase 5A lead-time v2
        for entry in man.get("phase5a_artifacts", {}).get("files", []):
            if "test_spotlight_leadtime_v2.json" in entry.get("file_path", ""):
                checks.append(("v1.1.5_phase5a", entry["file_path"], entry.get("sha256")))

        # All Phase 5A.2 (_nh5) artifacts
        for entry in man.get("phase5a2_artifacts", {}).get("files", []):
            checks.append(("v1.1.6_phase5a2", entry["file_path"], entry.get("sha256")))

    results: list[dict[str, Any]] = []
    for group, rel_path, expected in checks:
        if any(hid in rel_path for hid in SEALED_HOLDOUT_IDS):
            raise RuntimeError(f"Refusing to touch sealed holdout artifact: {rel_path}")
        if man.get("bundle_mode") == "hf_space" and rel_path.startswith("data/raw/"):
            full_p = data_raw_root / rel_path[len("data/raw/"):]
        else:
            full_p = root / rel_path
        if not full_p.exists():
            results.append({
                "group": group,
                "file": rel_path,
                "expected_sha256": expected,
                "sha256": None,
                "bytes": 0,
                "verified": False,
            })
            continue
        actual = sha256_file(full_p)
        results.append({
            "group": group,
            "file": rel_path,
            "expected_sha256": expected,
            "sha256": actual,
            "bytes": int(full_p.stat().st_size),
            "verified": bool(expected is not None and actual == expected),
        })
    return results


def get_case24_topology() -> dict[str, Any]:
    """Load IEEE RTS-24 topology and bus/fleet mappings from GridEnv (no power-flow solve)."""
    cfg = load_config()
    env = GridEnv(cfg)
    net = env.base_net

    trafo_hv_set = {int(i) for i in env.trafo_hv_bus_idx.tolist()}
    hv_share_map: dict[int, int] = {}
    for idx in env.trafo_hv_bus_idx.tolist():
        ii = int(idx)
        hv_share_map[ii] = hv_share_map.get(ii, 0) + 1

    buses: list[dict[str, Any]] = []
    idx_to_case: dict[int, int] = {}
    case_to_idx: dict[int, int] = {}
    for i in range(len(net.bus)):
        case_num = int(str(net.bus.loc[i, "name"]).strip())
        idx_to_case[i] = case_num
        case_to_idx[case_num] = i
        x, y = SCHEMATIC_RTS24_COORDS[case_num]
        buses.append({
            "bus_idx": i,
            "case_bus": case_num,
            "vn_kv": float(net.bus.loc[i, "vn_kv"]),
            "is_trafo_hv": i in trafo_hv_set,
            "trafo_share": int(hv_share_map.get(i, 0)),
            "x": x,
            "y": y,
        })

    # Lines (deduplicate parallel circuits while recording multiplicity)
    line_pairs: dict[tuple[int, int], int] = {}
    for _, r in net.line.iterrows():
        u = int(r["from_bus"])
        v = int(r["to_bus"])
        key = (min(u, v), max(u, v))
        line_pairs[key] = line_pairs.get(key, 0) + 1
    lines = [
        {"u_idx": u, "v_idx": v, "u_case": idx_to_case[u], "v_case": idx_to_case[v], "circuits": c}
        for (u, v), c in sorted(line_pairs.items())
    ]

    # All 5 transformers
    trafos: list[dict[str, Any]] = []
    for ti, r in net.trafo.iterrows():
        hv = int(r["hv_bus"])
        lv = int(r["lv_bus"])
        trafos.append({
            "trafo_idx": int(ti),
            "hv_idx": hv,
            "lv_idx": lv,
            "hv_case": idx_to_case[hv],
            "lv_case": idx_to_case[lv],
            "hv_kv": float(net.bus.loc[hv, "vn_kv"]),
            "lv_kv": float(net.bus.loc[lv, "vn_kv"]),
        })

    # Canonical fleet mapping (matches summary_nh5.json & GridEnv)
    summary = load_summary_nh5()
    fleet_mapping: dict[str, dict[str, Any]] = {}
    for fk, fv in summary["fleets"].items():
        b_indices = [int(x) for x in fv["bus_indices"]]
        b_cases = [idx_to_case[x] for x in b_indices]
        fleet_mapping[fk] = {
            "bus_indices": b_indices,
            "case_buses": b_cases,
            "label": f"{fk} (case {', '.join(str(c) for c in b_cases)})",
        }

    return {
        "buses": buses,
        "lines": lines,
        "trafos": trafos,
        "idx_to_case": idx_to_case,
        "case_to_idx": case_to_idx,
        "fleet_mapping": fleet_mapping,
        "trafo_mapping": summary["transformer_mapping"],
    }


def load_summary_nh5(path: Path = SUMMARY_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_availability_matrix(demo_dir: Path = DEMO_DIR) -> pd.DataFrame:
    """Discover all available Phase 5A.2 (_nh5) replay CSV combinations on disk."""
    rows: list[dict[str, Any]] = []
    if not demo_dir.exists():
        return pd.DataFrame(columns=["storm_id", "k_ref", "split", "fleet_id", "threshold_vkm", "file_path"])
    for p in sorted(demo_dir.glob("*_nh5.csv")):
        if "_long_" in p.name:
            continue
        m = _DEMO_FILE_RE.match(p.name)
        if not m:
            continue
        storm = m.group("storm")
        if storm in SEALED_HOLDOUT_IDS:
            continue
        tcode = m.group("tcode")
        thr = 2.086 if tcode is None else round(int(tcode) / 1000.0, 3)
        rows.append({
            "storm_id": storm,
            "k_ref": float(m.group("kref")),
            "split": int(m.group("split")),
            "fleet_id": m.group("fleet"),
            "threshold_vkm": thr,
            "file_path": str(p),
        })
    return pd.DataFrame(rows).sort_values(
        ["storm_id", "k_ref", "split", "fleet_id", "threshold_vkm"]
    ).reset_index(drop=True)


def load_replay_df(file_path: str | Path) -> pd.DataFrame:
    p = Path(file_path)
    if any(hid in p.name for hid in SEALED_HOLDOUT_IDS):
        raise RuntimeError(f"Refusing to load sealed holdout file: {p}")
    df = pd.read_csv(p)
    df["ts"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    return df


def load_target_y(storm_id: str, timestamps_utc: pd.Series | pd.Index) -> np.ndarray:
    """Load exact y_max_e_vkm from test_replays/{storm_id}_h30_replay.csv aligned to timestamps."""
    if storm_id in SEALED_HOLDOUT_IDS:
        raise RuntimeError(f"Refusing to load sealed holdout storm: {storm_id}")
    rp = DATA_RAW / "test_replays" / f"{storm_id}_h30_replay.csv"
    rep = pd.read_csv(rp, usecols=["timestamp_utc", "y_max_e_vkm"])
    rep_ts = pd.to_datetime(rep["timestamp_utc"], utc=True)
    rep = rep.assign(_ts=rep_ts).set_index("_ts")
    idx = pd.DatetimeIndex(pd.to_datetime(timestamps_utc, utc=True))
    return rep["y_max_e_vkm"].reindex(idx).to_numpy(dtype=np.float64)


def load_peak_bus_maps() -> tuple[pd.DataFrame, pd.DataFrame]:
    vdf = pd.read_csv(PEAK_VOLT_PATH)
    gdf = pd.read_csv(PEAK_GIC_PATH)
    return vdf, gdf


def load_provenance_summary() -> dict[str, Any]:
    fe = json.loads(FROZEN_EVAL_PATH.read_text(encoding="utf-8"))
    lt = json.loads(LEADTIME_V2_PATH.read_text(encoding="utf-8"))
    return {"frozen_eval": fe, "leadtime_v2": lt}


def _ledger_entry(
    v_min: np.ndarray,
    max_ieff: np.ndarray,
    rising_edge_engagements: int,
    total_armed_minutes: int,
    armed_duty_pct: float,
    false_alarm_engagements: int,
) -> dict[str, Any]:
    return {
        "peak_ieff_a_phase": round(float(np.nanmax(max_ieff)), 2) if np.any(np.isfinite(max_ieff)) else None,
        "min_ge_75a": int(np.sum(max_ieff >= 75.0)),
        "min_ge_25a": int(np.sum(max_ieff >= 25.0)),
        "v_min_pu": round(float(np.nanmin(v_min)), 6) if np.any(np.isfinite(v_min)) else None,
        "min_lt_0.92": int(np.sum(v_min < 0.92)),
        "switches": int(rising_edge_engagements),
        "armed_minutes": int(total_armed_minutes),
        "armed_duty_pct": round(float(armed_duty_pct), 2),
        "fa_switches": int(false_alarm_engagements),
    }


def compute_ledger_from_df(
    df: pd.DataFrame,
    y_target: np.ndarray,
    threshold_vkm: float,
    end_idx: int | None = None,
    nan_hold_min: int = NAN_HOLD_MIN,
    d_min: int = D_MIN,
) -> dict[str, dict[str, Any]]:
    """Compute exact 4-policy ledger using the dispatcher's own `dispatch_partial_blockers`.

    When `end_idx` is provided, truncates every series strictly to `[:end_idx]` (cumulative-to-t).
    When `end_idx` is None or `len(df)`, reproduces `summary_nh5.json` values exactly.
    """
    sl = slice(None, len(df) if end_idx is None else max(1, int(end_idx)))
    y_sub = np.asarray(y_target, dtype=np.float64)[sl]
    n = len(y_sub)

    al_n = df["alert_naive"].to_numpy(dtype=np.float64)[sl]
    al_m = df["alert_marginal"].to_numpy(dtype=np.float64)[sl]
    al_s = df["alert_solhelm"].to_numpy(dtype=np.float64)[sl]
    al_0 = np.zeros(n, dtype=np.float64)

    d_0 = dispatch_partial_blockers(al_0, d_min=d_min, y_target=y_sub, tier_threshold_vkm=threshold_vkm, nan_hold_min=0)
    d_n = dispatch_partial_blockers(al_n, d_min=d_min, y_target=y_sub, tier_threshold_vkm=threshold_vkm, nan_hold_min=nan_hold_min)
    d_m = dispatch_partial_blockers(al_m, d_min=d_min, y_target=y_sub, tier_threshold_vkm=threshold_vkm, nan_hold_min=nan_hold_min)
    d_s = dispatch_partial_blockers(al_s, d_min=d_min, y_target=y_sub, tier_threshold_vkm=threshold_vkm, nan_hold_min=nan_hold_min)

    return {
        "do_nothing": _ledger_entry(
            df["v_min_unblocked"].to_numpy(dtype=np.float64)[sl],
            df["max_ieff_unblocked"].to_numpy(dtype=np.float64)[sl],
            d_0.ledger.rising_edge_engagements,
            d_0.ledger.total_armed_minutes,
            d_0.ledger.armed_duty_pct,
            d_0.ledger.false_alarm_engagements or 0,
        ),
        "naive_e_05x": _ledger_entry(
            df["v_min_naive"].to_numpy(dtype=np.float64)[sl],
            df["max_ieff_naive"].to_numpy(dtype=np.float64)[sl],
            d_n.ledger.rising_edge_engagements,
            d_n.ledger.total_armed_minutes,
            d_n.ledger.armed_duty_pct,
            d_n.ledger.false_alarm_engagements or 0,
        ),
        "marginal_q95": _ledger_entry(
            df["v_min_marginal"].to_numpy(dtype=np.float64)[sl],
            df["max_ieff_marginal"].to_numpy(dtype=np.float64)[sl],
            d_m.ledger.rising_edge_engagements,
            d_m.ledger.total_armed_minutes,
            d_m.ledger.armed_duty_pct,
            d_m.ledger.false_alarm_engagements or 0,
        ),
        "solhelm_mond95": _ledger_entry(
            df["v_min_solhelm"].to_numpy(dtype=np.float64)[sl],
            df["max_ieff_solhelm"].to_numpy(dtype=np.float64)[sl],
            d_s.ledger.rising_edge_engagements,
            d_s.ledger.total_armed_minutes,
            d_s.ledger.armed_duty_pct,
            d_s.ledger.false_alarm_engagements or 0,
        ),
    }


def build_full_results_table(summary: dict[str, Any], fleet_mapping: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Flatten every storm x config x fleet x threshold x policy ledger row from summary_nh5.json."""
    rows: list[dict[str, Any]] = []
    for ckey, thr_map in summary["ledgers"].items():
        m = re.match(r"^(DST\d{4})_k(\d+\.\d{2})_split([01])_(K2|K3|T2|T3)$", ckey)
        if not m:
            continue
        storm, kref_s, sp_s, fk = m.groups()
        if storm in SEALED_HOLDOUT_IDS:
            continue
        case_str = ",".join(str(c) for c in fleet_mapping[fk]["case_buses"])
        for thr_s, pol_map in thr_map.items():
            for pkey in POLICY_KEYS:
                d = pol_map[pkey]
                rows.append({
                    "storm": storm,
                    "k_ref": float(kref_s),
                    "split": int(sp_s),
                    "fleet": f"{fk} ({case_str})",
                    "threshold_vkm": float(thr_s),
                    "policy": POLICY_LABELS[pkey],
                    "peak_ieff_A_ph": d["peak_ieff_a_phase"],
                    "min_ge_75A": d["min_ge_75a"],
                    "min_ge_25A": d["min_ge_25a"],
                    "v_min_pu": d["v_min_pu"],
                    "min_lt_0.92": d["min_lt_0.92"],
                    "switches_nh5": d["switches"],
                    "switches_old_nh0": d["switches_old_nh0"],
                    "fa_switches": d["fa_switches"],
                    "duty_pct": d["armed_duty_pct"],
                })
    return pd.DataFrame(rows)


def _armed_intervals(ts: pd.Series, armed: np.ndarray) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    arr = np.asarray(armed, dtype=bool)
    if len(arr) == 0 or not np.any(arr):
        return []
    padded = np.concatenate(([False], arr, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    return [(ts.iloc[int(a)], ts.iloc[int(b) - 1]) for a, b in zip(starts, ends)]


def window_bounds(df: pd.DataFrame, storm_id: str, window_mode: str) -> tuple[int, int]:
    """Return inclusive [start_idx, end_idx] for Peak or Full Storm window."""
    if window_mode == "Full Storm" or storm_id not in STORM_PEAK_WINDOWS:
        return 0, len(df) - 1
    ws_s, we_s = STORM_PEAK_WINDOWS[storm_id]
    ws = pd.Timestamp(ws_s)
    we = pd.Timestamp(we_s)
    mask = (df["ts"] >= ws) & (df["ts"] <= we)
    idxs = np.where(mask.to_numpy())[0]
    if len(idxs) == 0:
        return 0, len(df) - 1
    return int(idxs[0]), int(idxs[-1])


def format_regime_label(regime_val: Any) -> tuple[str, str]:
    """Map numeric/string regime codes to human-readable labels and pill colors."""
    if regime_val is None or (isinstance(regime_val, (float, np.floating)) and np.isnan(regime_val)):
        return "Gap / NaN", COLOR_NEUTRAL_BUS
    try:
        if pd.isna(regime_val):
            return "Gap / NaN", COLOR_NEUTRAL_BUS
    except Exception:
        pass
    if isinstance(regime_val, (int, float, np.integer, np.floating)):
        code = int(round(float(regime_val)))
        if code == 0:
            return "R0 Quiet", COLOR_EMERALD
        if code == 1:
            return "R1 Elevated", COLOR_AMBER
        if code == 2:
            return "R2 Storm", COLOR_CRIMSON
    s = str(regime_val).strip()
    if s in {"0", "0.0"} or "R0" in s:
        return "R0 Quiet", COLOR_EMERALD
    if s in {"1", "1.0"} or "R1" in s:
        return "R1 Elevated", COLOR_AMBER
    if s in {"2", "2.0"} or "R2" in s:
        return "R2 Storm", COLOR_CRIMSON
    return s, COLOR_NEUTRAL_BUS


def timestamp_to_naive_utc(ts_val: Any) -> datetime:
    """Convert any timestamp to a timezone-naive UTC datetime (prevents local-TZ drift in st.slider)."""
    t = pd.Timestamp(ts_val)
    if t.tzinfo is not None:
        t = t.tz_convert("UTC").tz_localize(None)
    return t.to_pydatetime()


def format_utc_clock(ts_val: Any) -> str:
    """Format timestamp unambiguously in UTC: 'YYYY-MM-DD HH:MM UTC'."""
    return timestamp_to_naive_utc(ts_val).strftime("%Y-%m-%d %H:%M UTC")


def naive_utc_to_index(
    dt_val: datetime,
    ts_series: pd.Series,
    win_start: int,
    win_end: int,
) -> int:
    """Map a timezone-naive UTC datetime back to the nearest index inside [win_start, win_end]."""
    target = pd.Timestamp(dt_val).tz_localize("UTC")
    sub = ts_series.iloc[win_start : win_end + 1]
    vals = sub.to_numpy(dtype="datetime64[ns]")
    t64 = target.to_datetime64()
    pos = int(np.searchsorted(vals, t64, side="left"))
    pos = max(0, min(len(vals) - 1, pos))
    if pos > 0 and abs(vals[pos] - t64) > abs(vals[pos - 1] - t64):
        pos -= 1
    return int(win_start + pos)


def format_map_title_and_pill(
    fleet_id: str,
    map_compare: str,
    solhelm_armed_at_t: bool,
) -> dict[str, Any]:
    """Return consistent map title, status pill label/color, and effective armed flag."""
    if map_compare == "Do Nothing":
        return {
            "use_armed": False,
            "title": "case24_ieee_rts • Do Nothing — Unblocked counterfactual",
            "pill_text": "DO NOTHING — UNBLOCKED",
            "pill_bg": "#475569",
        }
    use_armed = bool(solhelm_armed_at_t)
    status = "ARMED" if use_armed else "DISARMED"
    return {
        "use_armed": use_armed,
        "title": f"case24_ieee_rts • Solhelm policy — Fleet {fleet_id} {status}",
        "pill_text": f"SOLHELM {status}",
        "pill_bg": "#0891B2" if use_armed else "#334155",
    }


def get_summary_ledger_slice(
    summary: dict[str, Any],
    storm_id: str,
    k_ref: float,
    split: int,
    fleet_id: str,
    threshold_vkm: float,
) -> dict[str, dict[str, Any]]:
    """Read exact 4-policy ledger slice dynamically from summary_nh5.json."""
    ckey = f"{storm_id}_k{k_ref:.2f}_split{split}_{fleet_id}"
    return summary["ledgers"][ckey][f"{threshold_vkm:.3f}"]


def build_forecast_figure(
    df: pd.DataFrame,
    threshold_vkm: float,
    t_idx: int,
    win_start_idx: int,
    win_end_idx: int,
    height: int = 435,
) -> go.Figure:
    """Row 1 Left: |E| + q50 + Marginal q95 + Solhelm q95/band + threshold + Bz/v_sw strip."""
    sub = df.iloc[win_start_idx : win_end_idx + 1]
    t_cur = df["ts"].iloc[t_idx]
    reg_txt, _ = format_regime_label(df["regime"].iloc[t_idx])

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.045,
        row_heights=[0.58, 0.21, 0.21],
        subplot_titles=(
            f"Geoelectric Field |E| & Causal 30-min Upper Bounds   •   Regime at t: {reg_txt}",
            "L1 IMF Bz GSM [nT] (honest NaN gaps)",
            "L1 Solar Wind Speed v_sw [km/s] (honest NaN gaps)",
        ),
    )

    # Shaded Solhelm-armed regions on top panel
    for a_ts, b_ts in _armed_intervals(sub["ts"], sub["blocker_state_solhelm"].to_numpy()):
        fig.add_vrect(
            x0=a_ts, x1=b_ts, fillcolor=COLOR_SOLHELM_SHADE, line_width=0, layer="below", row=1, col=1
        )

    # Solhelm band from q50 to u95_mondrian
    fig.add_trace(
        go.Scatter(
            x=sub["ts"], y=sub["q50"], mode="lines",
            line=dict(color=COLOR_Q50, width=1.1),
            name="q50 median", connectgaps=False,
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=sub["ts"], y=sub["u95_mondrian"], mode="lines",
            line=dict(color=COLOR_SOLHELM, width=2.0),
            fill="tonexty", fillcolor=COLOR_SOLHELM_BAND,
            name="Solhelm Mondrian q95", connectgaps=False,
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=sub["ts"], y=sub["u95_marginal"], mode="lines",
            line=dict(color=COLOR_MARG, width=1.6, dash="dash"),
            name="Marginal CQR q95", connectgaps=False,
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=sub["ts"], y=sub["e_mag_vkm"], mode="lines",
            line=dict(color=COLOR_OBS, width=1.6),
            name="Observed |E|", connectgaps=False,
        ),
        row=1, col=1,
    )

    # Threshold line
    fig.add_hline(
        y=threshold_vkm,
        line=dict(color=COLOR_CRIMSON, width=1.2, dash="dot"),
        annotation_text=f"Threshold {threshold_vkm:.3f} V/km",
        annotation_position="top left",
        annotation_font=dict(size=10, color="#FCA5A5"),
        annotation_bgcolor="rgba(11,15,25,0.82)",
        annotation_borderpad=2,
        row=1, col=1,
    )

    # Bz GSM strip
    fig.add_trace(
        go.Scatter(
            x=sub["ts"], y=sub["bz_gsm"], mode="lines",
            line=dict(color="#60A5FA", width=1.3),
            name="Bz GSM", connectgaps=False, showlegend=False,
        ),
        row=2, col=1,
    )
    fig.add_hline(y=0.0, line=dict(color="rgba(148,163,184,0.35)", width=0.9), row=2, col=1)

    # v_sw strip
    fig.add_trace(
        go.Scatter(
            x=sub["ts"], y=sub["v_sw_kms"], mode="lines",
            line=dict(color="#34D399", width=1.3),
            name="v_sw", connectgaps=False, showlegend=False,
        ),
        row=3, col=1,
    )

    # Cursor at t across all 3 subplots
    fig.add_vline(x=t_cur, line=dict(color="#FDE047", width=1.4, dash="solid"))

    fig.update_layout(
        height=height,
        paper_bgcolor=BG_COLOR,
        plot_bgcolor=CARD_BG,
        font=dict(color=TEXT_COLOR, size=11),
        margin=dict(l=52, r=18, t=44, b=28),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.08, xanchor="left", x=0.0,
            bgcolor="rgba(0,0,0,0)", font=dict(size=10),
        ),
        hovermode="x",
        uirevision="solhelm-fc",
    )
    fig.update_yaxes(title_text="V/km", gridcolor=GRID_LINE, zeroline=False, row=1, col=1)
    fig.update_yaxes(title_text="nT", gridcolor=GRID_LINE, zeroline=False, row=2, col=1)
    fig.update_yaxes(title_text="km/s", gridcolor=GRID_LINE, zeroline=False, row=3, col=1)
    fig.update_xaxes(gridcolor=GRID_LINE)
    for ann in fig.layout.annotations:
        ann.font.size = 11
        ann.font.color = MUTED_TEXT
    return fig


def _bus_status_color(
    vm_pu: float | None,
    ieff_a_phase: float | None,
    is_trafo_hv: bool,
) -> tuple[str, str]:
    """Exact Phase 5B bus status color rule."""
    if vm_pu is None or np.isnan(vm_pu):
        return COLOR_NEUTRAL_BUS, "no per-bus state"
    if (is_trafo_hv and ieff_a_phase is not None and ieff_a_phase >= 75.0) or vm_pu < 0.92:
        return COLOR_CRIMSON, "alert (>=75 A/ph or V<0.92)"
    if (is_trafo_hv and ieff_a_phase is not None and ieff_a_phase >= 25.0) or vm_pu < 0.94:
        return COLOR_AMBER, "watch (>=25 A/ph or V<0.94)"
    return COLOR_EMERALD, "nominal"


def build_grid_map_figure(
    topology: dict[str, Any],
    fleet_id: str,
    armed: bool,
    split: int,
    compare_label: str,
    bus_volt_rows: pd.DataFrame | None = None,
    bus_gic_rows: pd.DataFrame | None = None,
    aggregate_v_min: float | None = None,
    aggregate_max_ieff: float | None = None,
    unavailable_note: str | None = None,
    title_override: str | None = None,
    height: int = 435,
) -> go.Figure:
    """Row 1 Right: schematic IEEE RTS-24 one-line network map."""
    fig = go.Figure()

    # Voltage zone divider
    fig.add_shape(
        type="line", x0=0.02, x1=0.98, y0=0.455, y1=0.455,
        line=dict(color="rgba(148,163,184,0.28)", width=1.0, dash="dot"),
    )
    fig.add_annotation(
        x=0.97, y=0.495, text="230 kV Area", showarrow=False,
        font=dict(size=10, color=MUTED_TEXT), xanchor="right",
    )
    fig.add_annotation(
        x=0.97, y=0.415, text="138 kV Area", showarrow=False,
        font=dict(size=10, color=MUTED_TEXT), xanchor="right",
    )

    bus_by_idx = {b["bus_idx"]: b for b in topology["buses"]}

    # Transmission lines
    lx, ly = [], []
    for ln in topology["lines"]:
        u = bus_by_idx[ln["u_idx"]]
        v = bus_by_idx[ln["v_idx"]]
        lx.extend([u["x"], v["x"], None])
        ly.extend([u["y"], v["y"], None])
    fig.add_trace(
        go.Scatter(
            x=lx, y=ly, mode="lines",
            line=dict(color="rgba(148,163,184,0.42)", width=1.5),
            hoverinfo="skip", showlegend=False,
        )
    )

    # 5 HV/LV Transformers
    tx, ty = [], []
    for tr in topology["trafos"]:
        u = bus_by_idx[tr["hv_idx"]]
        v = bus_by_idx[tr["lv_idx"]]
        tx.extend([u["x"], v["x"], None])
        ty.extend([u["y"], v["y"], None])
    fig.add_trace(
        go.Scatter(
            x=tx, y=ty, mode="lines",
            line=dict(color="rgba(250,204,21,0.58)", width=2.4, dash="dash"),
            hoverinfo="skip", name="HV/LV Transformer (5)",
        )
    )

    # Map per-bus values when exact DST0429 peak-window slice is supplied
    has_bus_states = (
        bus_volt_rows is not None and not bus_volt_rows.empty
        and bus_gic_rows is not None and not bus_gic_rows.empty
    )
    vm_map: dict[int, float] = {}
    gic_map: dict[int, float] = {}
    state_map: dict[int, str] = {}
    if has_bus_states:
        for _, r in bus_volt_rows.iterrows():
            vm_map[int(r["bus_id"])] = float(r["vm_pu"])
            state_map[int(r["bus_id"])] = str(r["substation_state"])
        for _, r in bus_gic_rows.iterrows():
            gic_map[int(r["bus_id"])] = float(r["gic_sub_A"])

    fleet_set = set(topology["fleet_mapping"][fleet_id]["bus_indices"])

    # Shield rings behind selected fleet buses
    fx, fy, fcolors, ftext = [], [], [], []
    for b in topology["buses"]:
        if b["bus_idx"] in fleet_set:
            fx.append(b["x"])
            fy.append(b["y"])
            fcolors.append(COLOR_SOLHELM if armed else "#64748B")
            ftext.append(
                f"Case Bus {b['case_bus']} ({'ARMED BLOCKED' if armed else 'fleet disarmed'})"
            )
    if fx:
        fig.add_trace(
            go.Scatter(
                x=fx, y=fy, mode="markers",
                marker=dict(
                    size=30,
                    color="rgba(34,211,238,0.16)" if armed else "rgba(100,116,139,0.10)",
                    line=dict(color=fcolors, width=3.0 if armed else 2.0),
                    symbol="circle",
                ),
                hoverinfo="text", text=ftext,
                showlegend=False,
            )
        )

    # Regular buses (circles) & HV Transformer buses (diamonds) — showlegend=False so legend color never shifts with bus stress
    for is_trafo, symbol, size in (
        (False, "circle", 16),
        (True, "diamond", 21),
    ):
        bx, by, bcol, btxt, blabel = [], [], [], [], []
        for b in topology["buses"]:
            if b["is_trafo_hv"] != is_trafo:
                continue
            bi = b["bus_idx"]
            bx.append(b["x"])
            by.append(b["y"])
            blabel.append(str(b["case_bus"]))
            if has_bus_states and bi in vm_map:
                vm = vm_map[bi]
                gs = gic_map.get(bi, float("nan"))
                if is_trafo and np.isfinite(gs):
                    share = b["trafo_share"] if split == 1 else 1
                    ieff = abs(gs) / (3.0 * share)
                else:
                    ieff = None
                col, status_txt = _bus_status_color(vm, ieff, is_trafo)
                bcol.append(col)
                ie_line = f"<br>|I_eff|: {ieff:.2f} A/ph" if ieff is not None else ""
                btxt.append(
                    f"<b>Case Bus {b['case_bus']}</b> ({int(b['vn_kv'])} kV)<br>"
                    f"State: {state_map.get(bi, 'grounded')}<br>"
                    f"V: {vm:.4f} p.u.<br>"
                    f"I_sub: {gs:.2f} A{ie_line}<br>"
                    f"Status: {status_txt}"
                )
            else:
                bcol.append(COLOR_NEUTRAL_BUS)
                btxt.append(
                    f"<b>Case Bus {b['case_bus']}</b> ({int(b['vn_kv'])} kV)<br>"
                    f"Per-bus state not available outside DST0429 01:30–03:00 UTC"
                )

        fig.add_trace(
            go.Scatter(
                x=bx, y=by, mode="markers+text",
                marker=dict(size=size, color=bcol, symbol=symbol, line=dict(color="#0B0F19", width=1.4)),
                text=blabel, textposition="middle center",
                textfont=dict(size=9, color="#F8FAFC"),
                hovertemplate="%{customdata}<extra></extra>",
                customdata=btxt,
                showlegend=False,
            )
        )

    # Neutral shape legend traces (never change color with bus stress)
    fig.add_trace(
        go.Scatter(
            x=[None], y=[None], mode="markers",
            marker=dict(size=10, color="#94A3B8", symbol="circle", line=dict(color="#0B0F19", width=1)),
            name="Substation Bus",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[None], y=[None], mode="markers",
            marker=dict(size=11, color="#94A3B8", symbol="diamond", line=dict(color="#0B0F19", width=1)),
            name="HV Trafo Bus (11, 12, 24)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[None], y=[None], mode="markers",
            marker=dict(
                size=13,
                color="rgba(34,211,238,0.16)" if armed else "rgba(100,116,139,0.10)",
                symbol="circle",
                line=dict(color=COLOR_SOLHELM if armed else "#64748B", width=2.4),
            ),
            name=f"Fleet {fleet_id} ({'armed' if armed else 'disarmed'})",
        )
    )

    # Aggregate badge / unavailable note
    if not has_bus_states:
        v_s = f"{aggregate_v_min:.4f} p.u." if aggregate_v_min is not None and np.isfinite(aggregate_v_min) else "NaN"
        i_s = f"{aggregate_max_ieff:.2f} A/ph" if aggregate_max_ieff is not None and np.isfinite(aggregate_max_ieff) else "NaN"
        note = unavailable_note or "per-bus states available for DST0429 01:30–03:00 UTC only"
        fig.add_annotation(
            x=0.5, y=1.02, text=f"Aggregate V_min: {v_s}  |  max |I_eff|: {i_s}  —  {note}",
            showarrow=False, font=dict(size=10, color="#FCD34D"),
            bgcolor="rgba(17,24,39,0.9)", bordercolor="rgba(245,158,11,0.45)", borderwidth=1, borderpad=4,
            xref="paper", yref="paper",
        )

    if title_override is not None:
        title_mode = title_override
    else:
        info = format_map_title_and_pill(fleet_id, compare_label, armed)
        title_mode = info["title"]
    fig.update_layout(
        title=dict(text=title_mode, font=dict(size=11.5, color=TEXT_COLOR), x=0.02, y=0.97),
        height=height,
        paper_bgcolor=BG_COLOR,
        plot_bgcolor=CARD_BG,
        font=dict(color=TEXT_COLOR, size=11),
        margin=dict(l=10, r=10, t=46, b=52),
        xaxis=dict(visible=False, range=[0.0, 1.0]),
        yaxis=dict(visible=False, range=[0.0, 1.05]),
        legend=dict(
            orientation="h", yanchor="top", y=-0.01, xanchor="center", x=0.5,
            bgcolor="rgba(0,0,0,0)", font=dict(size=9),
        ),
        uirevision="solhelm-map",
        annotations=list(fig.layout.annotations) + [
            dict(
                x=0.5, y=-0.105, xref="paper", yref="paper",
                text="Emerald: Nominal  |  Amber: ≥25 A/ph or V<0.94  |  Crimson: ≥75 A/ph or V<0.92  |  Cyan ring: Fleet armed",
                showarrow=False, font=dict(size=9, color="#CBD5E1"), xanchor="center",
            ),
            dict(
                x=0.02, y=0.01, xref="paper", yref="paper",
                text="schematic one-line layout, not geographic",
                showarrow=False, font=dict(size=8.5, color=MUTED_TEXT), xanchor="left",
            ),
        ],
    )
    return fig


def build_voltage_gic_figure(
    df: pd.DataFrame,
    t_idx: int,
    win_start_idx: int,
    win_end_idx: int,
    show_naive: bool = False,
    height: int = 330,
) -> go.Figure:
    """Row 2: synchronized V_min(t) and max |I_eff|(t) traces across policies."""
    sub = df.iloc[win_start_idx : win_end_idx + 1]
    t_cur = df["ts"].iloc[t_idx]

    fig = make_subplots(
        rows=1,
        cols=2,
        shared_xaxes=True,
        horizontal_spacing=0.07,
        subplot_titles=(
            "Minimum Bus Voltage V_min(t) [p.u.]",
            "Peak Transformer |I_eff|(t) [A/phase]",
        ),
    )

    series = [
        ("Do Nothing", "v_min_unblocked", "max_ieff_unblocked", COLOR_DO_NOTHING, "dot", 1.5),
        ("Marginal CQR q95", "v_min_marginal", "max_ieff_marginal", COLOR_MARG, "dash", 1.6),
        ("Solhelm Mondrian q95", "v_min_solhelm", "max_ieff_solhelm", COLOR_SOLHELM, "solid", 2.1),
    ]
    if show_naive:
        series.insert(1, ("Naive |E| >= 0.5x", "v_min_naive", "max_ieff_naive", COLOR_NAIVE, "dashdot", 1.4))

    for label, vcol, icol, col, dash, w in series:
        fig.add_trace(
            go.Scatter(
                x=sub["ts"], y=sub[vcol], mode="lines",
                line=dict(color=col, width=w, dash=dash),
                name=label, legendgroup=label, connectgaps=False,
            ),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=sub["ts"], y=sub[icol], mode="lines",
                line=dict(color=col, width=w, dash=dash),
                name=label, legendgroup=label, showlegend=False, connectgaps=False,
            ),
            row=1, col=2,
        )

    fig.add_hline(
        y=0.92, line=dict(color=COLOR_CRIMSON, width=1.1, dash="dot"),
        annotation_text="Policy 0.92 p.u.", annotation_position="bottom left",
        annotation_font=dict(size=9, color="#FCA5A5"), row=1, col=1,
    )
    fig.add_hline(
        y=75.0, line=dict(color=COLOR_CRIMSON, width=1.2, dash="dot"),
        annotation_text="NERC TPL-007 screening threshold (75 A/ph)",
        annotation_position="top left",
        annotation_font=dict(size=9, color="#FCA5A5"), row=1, col=2,
    )

    fig.add_vline(x=t_cur, line=dict(color="#FDE047", width=1.3), row=1, col=1)
    fig.add_vline(x=t_cur, line=dict(color="#FDE047", width=1.3), row=1, col=2)

    fig.update_layout(
        height=height,
        paper_bgcolor=BG_COLOR,
        plot_bgcolor=CARD_BG,
        font=dict(color=TEXT_COLOR, size=11),
        margin=dict(l=52, r=18, t=42, b=28),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.12, xanchor="left", x=0.0,
            bgcolor="rgba(0,0,0,0)", font=dict(size=10),
        ),
        hovermode="x",
        uirevision="solhelm-vg",
    )
    fig.update_yaxes(title_text="p.u.", gridcolor=GRID_LINE, zeroline=False, row=1, col=1)
    fig.update_yaxes(title_text="A/phase", gridcolor=GRID_LINE, zeroline=False, row=1, col=2)
    fig.update_xaxes(gridcolor=GRID_LINE)
    for ann in fig.layout.annotations:
        ann.font.size = 11
        ann.font.color = MUTED_TEXT
    return fig
