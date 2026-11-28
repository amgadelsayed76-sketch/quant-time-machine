"""FRED API client — St. Louis Federal Reserve Economic Data.

Free key required: fred.stlouisfed.org/docs/api/api_key.html
Set FRED_API_KEY in .env or pass directly.

IS_PAPER=True | EXECUTION_BLOCKED=True | READ_ONLY=True

Key series used by QTM:
  CPIAUCSL   — CPI All Urban Consumers (monthly)
  CPILFESL   — Core CPI ex Food & Energy (monthly)
  PPIACO     — PPI All Commodities (monthly)
  PCE        — Personal Consumption Expenditures (monthly)
  PCEPILFE   — Core PCE Price Index (monthly)
  GDP        — Gross Domestic Product (quarterly)
  PAYEMS     — Nonfarm Payrolls (monthly)
  UNRATE     — Unemployment Rate (monthly)
  RSAFS      — Retail Sales (monthly)
  GS10       — 10-Year Treasury Constant Maturity Rate (daily)
  GS2        — 2-Year Treasury Constant Maturity Rate (daily)
  GS30       — 30-Year Treasury Constant Maturity Rate (daily)
  T10YIE     — 10-Year Breakeven Inflation Rate (daily)
  DFII10     — 10-Year Real Treasury Rate (daily)
  DFEDTARU   — Fed Funds Rate Upper Target (daily)
  DFEDTARL   — Fed Funds Rate Lower Target (daily)
  WALCL      — Fed Balance Sheet Total Assets (weekly)
  T10Y2Y     — 10Y-2Y Treasury Spread (daily)
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Optional

import pandas as pd
import requests

from quant.config import get_settings

logger = logging.getLogger(__name__)

IS_PAPER = True
EXECUTION_BLOCKED = True
READ_ONLY = True

FRED_BASE = "https://api.stlouisfed.org/fred"
_PAUSE_SECONDS = 0.3
_TIMEOUT = 20

# ── Well-known series used throughout QTM Macro ───────────────────────────────
SERIES = {
    # Inflation
    "CPI":          "CPIAUCSL",
    "CORE_CPI":     "CPILFESL",
    "PPI":          "PPIACO",
    "PCE":          "PCE",
    "CORE_PCE":     "PCEPILFE",
    # Growth / labour
    "GDP":          "GDP",
    "NFP":          "PAYEMS",
    "UNEMPLOYMENT": "UNRATE",
    "RETAIL_SALES": "RSAFS",
    # Rates & spreads
    "YIELD_2Y":     "GS2",
    "YIELD_5Y":     "GS5",
    "YIELD_10Y":    "GS10",
    "YIELD_30Y":    "GS30",
    "REAL_10Y":     "DFII10",
    "BREAKEVEN_10Y":"T10YIE",
    "SPREAD_10Y2Y": "T10Y2Y",
    # Fed policy
    "FFR_UPPER":    "DFEDTARU",
    "FFR_LOWER":    "DFEDTARL",
    "FED_BALANCE":  "WALCL",
}


@dataclass
class FREDObservation:
    series_id: str
    date: date
    value: Optional[float]
    realtime_start: Optional[str] = None  # for point-in-time queries


@dataclass
class FREDSeries:
    series_id: str
    title: str
    frequency: str
    units: str
    seasonal_adjustment: str
    observations: list[FREDObservation] = field(default_factory=list)
    fetched_at: str = field(
        default_factory=lambda: datetime.now(tz=timezone.utc).isoformat()
    )

    def to_series(self) -> pd.Series:
        """Return a pandas Series indexed by date, NaN for missing values."""
        data = {
            obs.date: obs.value
            for obs in self.observations
            if obs.value is not None
        }
        s = pd.Series(data, name=self.series_id)
        s.index = pd.to_datetime(s.index)
        return s.sort_index()


class FREDClient:
    """Read-only FRED API client.

    Requires FRED_API_KEY in .env (free from fred.stlouisfed.org).
    Falls back gracefully if the key is missing — returns empty series
    with a logged warning rather than raising.
    """

    def __init__(self, api_key: Optional[str] = None) -> None:
        self._key = api_key or get_settings().fred_api_key
        self._session = requests.Session()
        self._session.headers["User-Agent"] = "quant-time-machine/1.3.0 research@example.com"

    def _get(self, endpoint: str, params: dict) -> dict:
        if not self._key:
            logger.warning("FRED_API_KEY not set — FRED data unavailable")
            return {}
        params = {**params, "api_key": self._key, "file_type": "json"}
        url = f"{FRED_BASE}/{endpoint}"
        try:
            resp = self._session.get(url, params=params, timeout=_TIMEOUT)
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as exc:
            logger.error("FRED API error [%s]: %s", endpoint, exc)
            return {}

    def get_series_info(self, series_id: str) -> dict:
        """Fetch metadata for a series."""
        data = self._get("series", {"series_id": series_id})
        serieses = data.get("seriess", [{}])
        return serieses[0] if serieses else {}

    def get_observations(
        self,
        series_id: str,
        observation_start: Optional[str] = None,
        observation_end: Optional[str] = None,
        realtime_start: Optional[str] = None,
    ) -> FREDSeries:
        """Fetch observations for a FRED series.

        Parameters
        ----------
        series_id : str
            FRED series ID (e.g. "CPIAUCSL").
        observation_start / observation_end : str, optional
            Date range in "YYYY-MM-DD" format.
        realtime_start : str, optional
            Point-in-time query — only data available as of this date.
            Use for backtesting to avoid look-ahead bias.
        """
        info = self.get_series_info(series_id)
        params: dict = {"series_id": series_id}
        if observation_start:
            params["observation_start"] = observation_start
        if observation_end:
            params["observation_end"] = observation_end
        if realtime_start:
            params["realtime_start"] = realtime_start

        data = self._get("series/observations", params)
        raw_obs = data.get("observations", [])

        observations = []
        for obs in raw_obs:
            val_str = obs.get("value", ".")
            value = None if val_str == "." else _safe_float(val_str)
            observations.append(FREDObservation(
                series_id=series_id,
                date=date.fromisoformat(obs["date"]),
                value=value,
                realtime_start=obs.get("realtime_start"),
            ))

        time.sleep(_PAUSE_SECONDS)
        return FREDSeries(
            series_id=series_id,
            title=info.get("title", series_id),
            frequency=info.get("frequency_short", ""),
            units=info.get("units", ""),
            seasonal_adjustment=info.get("seasonal_adjustment_short", ""),
            observations=observations,
        )

    def get_series(
        self,
        series_id: str,
        start: Optional[str] = None,
        end: Optional[str] = None,
        realtime_start: Optional[str] = None,
    ) -> pd.Series:
        """Convenience wrapper — returns a pandas Series directly."""
        fred_series = self.get_observations(series_id, start, end, realtime_start)
        return fred_series.to_series()

    def get_multiple(
        self,
        series_ids: list[str],
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> pd.DataFrame:
        """Fetch multiple series and return as a DataFrame (aligned by date)."""
        frames: dict[str, pd.Series] = {}
        for sid in series_ids:
            s = self.get_series(sid, start, end)
            if not s.empty:
                frames[sid] = s
        if not frames:
            return pd.DataFrame()
        return pd.DataFrame(frames)

    def get_named(self, name: str, start: Optional[str] = None) -> pd.Series:
        """Fetch a series by its QTM name (e.g. 'CORE_CPI', 'YIELD_10Y')."""
        series_id = SERIES.get(name.upper())
        if not series_id:
            raise KeyError(f"Unknown QTM macro series name: '{name}'. Known: {sorted(SERIES)}")
        return self.get_series(series_id, start)


def _safe_float(value: str) -> Optional[float]:
    try:
        return float(value)
    except (ValueError, TypeError):
        return None
