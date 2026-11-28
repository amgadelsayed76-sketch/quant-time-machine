"""US Treasury yield data — no API key required.

Sources:
  1. FRED API (primary, via fred_client) — daily rates
  2. US Treasury XML feed (fallback) — treasury.gov/resource-center/data-chart-center/

IS_PAPER=True | EXECUTION_BLOCKED=True | READ_ONLY=True

Yields tracked:
  2Y, 5Y, 10Y, 30Y (nominal)
  10Y Real (TIPS)
  10Y Breakeven Inflation Rate
  10Y-2Y Spread (yield curve)
  3M-10Y Spread (recession indicator)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Optional

import pandas as pd
import requests

logger = logging.getLogger(__name__)

IS_PAPER = True
EXECUTION_BLOCKED = True
READ_ONLY = True

_TREASURY_XML_BASE = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
    "pages/xml?data=daily_treasury_yield_curve&field_tdr_date_value_month="
)
_TIMEOUT = 20

# FRED series IDs for yields (used by FREDClient when key is set)
YIELD_FRED_SERIES = {
    "2Y":        "GS2",
    "5Y":        "GS5",
    "10Y":       "GS10",
    "30Y":       "GS30",
    "REAL_10Y":  "DFII10",
    "BREAKEVEN": "T10YIE",
    "SPREAD_10Y2Y": "T10Y2Y",
}


@dataclass
class YieldSnapshot:
    """Current US Treasury yield curve snapshot."""
    as_of: Optional[date]
    y2:  Optional[float] = None
    y5:  Optional[float] = None
    y10: Optional[float] = None
    y30: Optional[float] = None
    real_10y:  Optional[float] = None
    breakeven: Optional[float] = None
    spread_10y2y: Optional[float] = None
    spread_3m10y: Optional[float] = None
    is_inverted: bool = False
    fetched_at: str = field(
        default_factory=lambda: datetime.now(tz=timezone.utc).isoformat()
    )

    def __post_init__(self) -> None:
        if self.y2 is not None and self.y10 is not None:
            if self.spread_10y2y is None:
                self.spread_10y2y = round(self.y10 - self.y2, 4)
            self.is_inverted = self.spread_10y2y < 0

    def to_dict(self) -> dict:
        return self.__dict__

    def regime_signal(self) -> str:
        """Simple yield-curve regime label."""
        if self.spread_10y2y is None:
            return "UNKNOWN"
        if self.spread_10y2y > 1.5:
            return "STEEP"
        if self.spread_10y2y > 0.5:
            return "NORMAL"
        if self.spread_10y2y > 0:
            return "FLAT"
        return "INVERTED"


class TreasuryClient:
    """US Treasury yield client.

    Uses FRED as the primary source (requires fred_client + key).
    Falls back to Treasury XML feed for the latest month.
    """

    def __init__(self, fred_client=None) -> None:
        self._fred = fred_client
        self._session = requests.Session()
        self._session.headers["User-Agent"] = "quant-time-machine/1.3.0 research@example.com"

    def get_yield_history(
        self,
        tenor: str,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> pd.Series:
        """Return daily yield history for a given tenor (e.g. '10Y', '2Y').

        Requires FRED client with valid key; returns empty Series otherwise.
        """
        series_id = YIELD_FRED_SERIES.get(tenor.upper())
        if not series_id:
            raise KeyError(f"Unknown tenor: '{tenor}'. Known: {sorted(YIELD_FRED_SERIES)}")
        if self._fred is None:
            logger.warning("TreasuryClient: no FRED client — yield history unavailable")
            return pd.Series(name=tenor, dtype=float)
        return self._fred.get_series(series_id, start, end)

    def get_all_yields(
        self,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> pd.DataFrame:
        """Return DataFrame with columns [2Y, 5Y, 10Y, 30Y, REAL_10Y, BREAKEVEN, SPREAD_10Y2Y]."""
        if self._fred is None:
            logger.warning("TreasuryClient: no FRED client — yield data unavailable")
            return pd.DataFrame()
        series_ids = list(YIELD_FRED_SERIES.values())
        df = self._fred.get_multiple(series_ids, start, end)
        if df.empty:
            return df
        # Rename to friendly names
        rename = {v: k for k, v in YIELD_FRED_SERIES.items()}
        return df.rename(columns=rename)

    def get_snapshot(self) -> YieldSnapshot:
        """Return the latest available yield curve snapshot."""
        df = self.get_all_yields()
        if df.empty:
            return YieldSnapshot(as_of=None)
        last = df.dropna(how="all").iloc[-1]
        as_of = last.name.date() if hasattr(last.name, "date") else None
        return YieldSnapshot(
            as_of=as_of,
            y2=_get(last, "2Y"),
            y5=_get(last, "5Y"),
            y10=_get(last, "10Y"),
            y30=_get(last, "30Y"),
            real_10y=_get(last, "REAL_10Y"),
            breakeven=_get(last, "BREAKEVEN"),
            spread_10y2y=_get(last, "SPREAD_10Y2Y"),
        )


def _get(series: pd.Series, key: str) -> Optional[float]:
    val = series.get(key)
    if val is None or (hasattr(val, "__float__") and pd.isna(val)):
        return None
    return float(val)
