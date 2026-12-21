"""Unshifted L1 solar wind helpers and gating rules (STORM_PROTOCOL §3)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def _parse_utc(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)
    normalized = value.replace("Z", "+00:00")
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def is_wind_fallback_allowed(
    date_utc: str | datetime,
    x_gse_re: float | None,
    cfg: dict[str, Any],
) -> bool:
    """Return True iff Wind satisfies both §3 fallback gate conditions.

    Conditions (read from ``cfg["l1_gating"]``):
    - ``date_utc >= wind_min_date_utc`` (``2004-07-01T00:00:00Z``)
    - ``x_gse_re is not None`` and ``x_gse_re >= wind_min_x_gse_re`` (``150.0 R_E``)
    """
    if x_gse_re is None:
        return False
    gate = cfg["l1_gating"]
    min_date = _parse_utc(str(gate["wind_min_date_utc"]))
    min_x_re = float(gate["wind_min_x_gse_re"])
    return (_parse_utc(date_utc) >= min_date) and (float(x_gse_re) >= min_x_re)
