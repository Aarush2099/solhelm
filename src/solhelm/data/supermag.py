
"""SuperMAG station data pull and caching (STORM_PROTOCOL data provenance rules).

The SuperMAG user ID is read from the git-ignored ``.env`` file (``SUPERMAG_USER_ID``)
and is never printed or written to any output.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = REPO_ROOT / "data" / "raw" / "supermag"
MANIFEST_PATH = REPO_ROOT / "data" / "raw" / "MANIFEST.json"


def load_supermag_user_id(env_path: Path | None = None) -> str:
    """Return ``SUPERMAG_USER_ID`` from the environment or ``.env`` without echoing it."""
    value = os.environ.get("SUPERMAG_USER_ID", "").strip()
    if value:
        return value
    path = env_path or (REPO_ROOT / ".env")
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            stripped = line.strip()
            if stripped.startswith("export "):
                stripped = stripped[len("export "):].strip()
            if "=" not in stripped or stripped.startswith("#"):
                continue
            key, val = stripped.split("=", 1)
            if key.strip() == "SUPERMAG_USER_ID":
                value = val.strip().strip('"').strip("'")
                break
    if not value:
        raise RuntimeError("SUPERMAG_USER_ID is missing or empty in environment/.env")
    return value


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def redacted_request_url(start_utc: str, extent_s: int, flags: str, station: str) -> str:
    """Public request URL with the logon replaced by a placeholder."""
    from supermag_api.supermag_api import sm_coreurl, sm_keycheck_data

    url = sm_coreurl("data-api.php", "<SUPERMAG_USER_ID>", start_utc, extent_s)
    url += sm_keycheck_data(flags)
    url += "&station=" + station.upper()
    return url


def pull_station(
    station: str,
    start_utc: str,
    extent_s: int,
    flags: str = "all",
) -> tuple[Any, dict[str, Any]]:
    """Fetch one station and cache the raw JSON response under ``data/raw/supermag``.

    Returns ``(records, provenance)``. Raises on a failed request.
    """
    from supermag_api import supermag_api as sm

    logon = load_supermag_user_id()
    retrieved_at = datetime.now(timezone.utc).replace(microsecond=0)
    status, records = sm.SuperMAGGetData(logon, start_utc, extent_s, flags, station, FORMAT="list")
    del logon
    if status != 1 or not isinstance(records, list) or not records:
        detail = records if not isinstance(records, list) else f"{len(records)} records"
        raise RuntimeError(f"SuperMAG request failed (status={status}): {detail}")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    stamp = start_utc.replace(":", "").replace("-", "")
    out_path = RAW_DIR / f"{station.upper()}_{stamp}_{extent_s}s.json"
    out_path.write_text(json.dumps(records), encoding="utf-8")

    provenance = {
        "dataset_id": "SuperMAG data-api",
        "station": station.upper(),
        "parameters": flags,
        "start_utc": start_utc,
        "extent_s": int(extent_s),
        "url": redacted_request_url(start_utc, extent_s, flags, station),
        "retrieved_at_utc": retrieved_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "file_path": out_path.relative_to(REPO_ROOT).as_posix(),
        "bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
        "records": len(records),
    }
    return records, provenance


def append_manifest(entries: list[dict[str, Any]], key: str = "raw_files") -> None:
    """Append provenance entries to ``data/raw/MANIFEST.json`` without clobbering."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    existing = manifest.setdefault(key, [])
    known = {(e.get("file_path"), e.get("sha256")) for e in existing}
    for entry in entries:
        if (entry.get("file_path"), entry.get("sha256")) not in known:
            existing.append(entry)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


SUPERMAG_SENTINEL_ABS = 99999.0  # SuperMAG missing-data marker is 999999; mask |value| >= 99999


def mask_supermag_sentinels(
    b_n: "np.ndarray",
    b_e: "np.ndarray",
    threshold: float = SUPERMAG_SENTINEL_ABS,
) -> tuple["np.ndarray", "np.ndarray"]:
    """Return copies of ``b_n``/``b_e`` with SuperMAG missing sentinels set to ``NaN``.

    A minute is masked in BOTH components if either component is missing
    (``|value| >= threshold`` or already ``NaN``), so ``|E|`` is never computed
    from a sentinel. Call this before ``impedance.b_to_e_causal``.
    """
    import numpy as np

    n = np.array(b_n, dtype=np.float64, copy=True)
    e = np.array(b_e, dtype=np.float64, copy=True)
    if n.shape != e.shape:
        raise ValueError("b_n and b_e must have the same shape")
    bad = ~np.isfinite(n) | ~np.isfinite(e) | (np.abs(n) >= threshold) | (np.abs(e) >= threshold)
    n[bad] = np.nan
    e[bad] = np.nan
    return n, e
