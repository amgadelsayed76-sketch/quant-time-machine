"""BLS JSON API v2 client — US Bureau of Labor Statistics.

No API key required for basic queries (up to 50 series, 20 years).
Key registration (free) allows 500 queries/day: data.bls.gov/registrationEngine/

IS_PAPER=True | EXECUTION_BLOCKED=True | READ_ONLY=True

Key series IDs:
  CUUR0000SA0    — CPI-U All Items (not seasonally adjusted)
  CUSR0000SA0    — CPI-U All Items (seasonally adjusted)
  CUSR0000SA0L1E — Core CPI (SA, ex Food & Energy)
  WPSFD4        — PPI Finished Goods (SA)
  CEU0000000001  — Total Nonfarm Payrolls
  LNS14000000   — Unemployment Rate (SA)
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import pandas as pd
import requests

logger = logging.getLogger(__name__)

IS_PAPER = True
EXECUTION_BLOCKED = True
READ_ONLY = True

BLS_BASE = "https://api.bls.gov/publicAPI/2/timeseries/data/"
_PAUSE_SECONDS = 0.5
_TIMEOUT = 25

BLS_SERIES = {
    "CPI":          "CUSR0000SA0",
    "CORE_CPI":     "CUSR0000SA0L1E",
    "PPI":          "WPSFD4",
    "NFP":          "CEU0000000001",
    "UNEMPLOYMENT": "LNS14000000",
    "REAL_EARNINGS":"CES0500000003",
}


@dataclass
class BLSRelease:
    """A single BLS data release with initial and any revised values."""
    series_id: str
    year: int
    period: str         # e.g. "M10" for October, "M13" for annual
    period_name: str    # e.g. "October"
    value: Optional[float]
    footnotes: list[str] = field(default_factory=list)


@dataclass
class BLSSeries:
    series_id: str
    catalog_title: str = ""
    releases: list[BLSRelease] = field(default_factory=list)
    fetched_at: str = field(
        default_factory=lambda: datetime.now(tz=timezone.utc).isoformat()
    )

    def to_series(self) -> pd.Series:
        """Return monthly pandas Series (index = last day of period month)."""
        data: dict = {}
        for r in self.releases:
            if r.value is None:
                continue
            if r.period.startswith("M") and r.period != "M13":
                month = int(r.period[1:])
                ts = pd.Timestamp(year=r.year, month=month, day=1) + pd.offsets.MonthEnd(0)
                data[ts] = r.value
        s = pd.Series(data, name=self.series_id)
        return s.sort_index()


class BLSClient:
    """Read-only BLS JSON API v2 client.

    Works without an API key (rate-limited). Pass api_key for higher limits.
    """

    def __init__(self, api_key: Optional[str] = None) -> None:
        self._key = api_key
        self._session = requests.Session()
        self._session.headers.update({
            "User-Agent": "quant-time-machine/1.3.0 research@example.com",
            "Content-Type": "application/json",
        })

    def get_series(
        self,
        series_ids: list[str],
        start_year: Optional[int] = None,
        end_year: Optional[int] = None,
        catalog: bool = True,
    ) -> dict[str, BLSSeries]:
        """Fetch one or more BLS series (max 50 at a time for v2).

        Returns dict mapping series_id → BLSSeries.
        """
        if not series_ids:
            return {}

        current_year = datetime.now().year
        payload: dict = {
            "seriesid": series_ids[:50],
            "startyear": str(start_year or current_year - 5),
            "endyear": str(end_year or current_year),
            "catalog": catalog,
        }
        if self._key:
            payload["registrationkey"] = self._key

        try:
            resp = self._session.post(BLS_BASE, json=payload, timeout=_TIMEOUT)
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as exc:
            logger.error("BLS API error: %s", exc)
            return {}

        if data.get("status") != "REQUEST_SUCCEEDED":
            msg = data.get("message", ["Unknown BLS error"])
            logger.warning("BLS API: %s", msg)
            return {}

        results: dict[str, BLSSeries] = {}
        for series_data in data.get("Results", {}).get("series", []):
            sid = series_data["seriesID"]
            catalog_info = series_data.get("catalog", {})
            releases = []
            for item in series_data.get("data", []):
                val_str = item.get("value", "")
                value = _safe_float(val_str)
                footnotes = [f.get("text", "") for f in item.get("footnotes", []) if f.get("text")]
                releases.append(BLSRelease(
                    series_id=sid,
                    year=int(item["year"]),
                    period=item["period"],
                    period_name=item.get("periodName", ""),
                    value=value,
                    footnotes=footnotes,
                ))
            results[sid] = BLSSeries(
                series_id=sid,
                catalog_title=catalog_info.get("series_title", ""),
                releases=releases,
            )

        time.sleep(_PAUSE_SECONDS)
        return results

    def get_named(self, name: str, start_year: Optional[int] = None) -> pd.Series:
        """Fetch a series by QTM name (e.g. 'CPI', 'CORE_CPI', 'NFP')."""
        series_id = BLS_SERIES.get(name.upper())
        if not series_id:
            raise KeyError(f"Unknown BLS series name: '{name}'. Known: {sorted(BLS_SERIES)}")
        current_year = datetime.now().year
        results = self.get_series([series_id], start_year, current_year)
        bls = results.get(series_id)
        if bls is None:
            return pd.Series(name=name, dtype=float)
        return bls.to_series()

    def get_latest_release(self, name: str) -> Optional[BLSRelease]:
        """Return the most recent data point for a named series."""
        series_id = BLS_SERIES.get(name.upper())
        if not series_id:
            return None
        current_year = datetime.now().year
        results = self.get_series([series_id], current_year - 1, current_year)
        bls = results.get(series_id)
        if not bls or not bls.releases:
            return None
        return max(bls.releases, key=lambda r: (r.year, r.period))


def _safe_float(value: str) -> Optional[float]:
    try:
        return float(value)
    except (ValueError, TypeError):
        return None
