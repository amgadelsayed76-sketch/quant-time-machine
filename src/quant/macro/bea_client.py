"""BEA (Bureau of Economic Analysis) API client — QTM v1.3.0.

Data: PCE (Personal Consumption Expenditures), GDP, National Income.
Free API key: apps.bea.gov/API/signup/

IS_PAPER=True | EXECUTION_BLOCKED=True | READ_ONLY=True

Key datasets:
  NIPA Table 2.3.4 — PCE Price Indexes (monthly)
  NIPA Table 1.1.1 — GDP (quarterly)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import pandas as pd
import requests

logger = logging.getLogger(__name__)

IS_PAPER = True
EXECUTION_BLOCKED = True
READ_ONLY = True

BEA_BASE_URL = "https://apps.bea.gov/api/data"

# Key series line numbers in NIPA tables
BEA_PCE_LINES = {
    "PCE_TOTAL":    {"TableName": "T20304", "LineNumber": "1"},
    "CORE_PCE":     {"TableName": "T20304", "LineNumber": "2"},
    "PCE_ENERGY":   {"TableName": "T20304", "LineNumber": "9"},
    "PCE_FOOD":     {"TableName": "T20304", "LineNumber": "11"},
}

BEA_GDP_LINES = {
    "REAL_GDP_YOY": {"TableName": "T10101", "LineNumber": "1"},
}


@dataclass
class BEAObservation:
    series_name: str
    period: str           # "2026Q2" or "2026M10"
    value: float
    year: int
    quarter_or_month: str


@dataclass
class BEASeries:
    series_name: str
    description: str
    unit: str
    frequency: str
    observations: list[BEAObservation] = field(default_factory=list)
    fetched_at: str = field(
        default_factory=lambda: datetime.now(tz=timezone.utc).isoformat()
    )

    def to_series(self) -> pd.Series:
        """Convert to pd.Series indexed by period string."""
        data = {obs.period: obs.value for obs in self.observations}
        s = pd.Series(data, name=self.series_name, dtype=float)
        return s.sort_index()


class BEAClient:
    """Light BEA API client using raw HTTP requests.

    Parameters
    ----------
    api_key : str, optional
        BEA API key. Falls back to empty Series with a warning if missing.
    """

    def __init__(self, api_key: Optional[str] = None) -> None:
        self._key = api_key or ""
        if not self._key:
            logger.warning(
                "BEAClient: no API key provided. "
                "Get a free key at apps.bea.gov/API/signup/"
            )

    def _get(self, params: dict) -> Optional[dict]:
        if not self._key:
            return None
        base = {
            "UserID": self._key,
            "method": "GetData",
            "ResultFormat": "JSON",
        }
        base.update(params)
        try:
            resp = requests.get(BEA_BASE_URL, params=base, timeout=15)
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as exc:
            logger.warning("BEAClient request failed: %s", exc)
            return None

    def get_nipa_table(
        self,
        table_name: str,
        frequency: str = "M",
        year: str = "LAST5",
    ) -> Optional[dict]:
        """Fetch a NIPA table from BEA.

        Parameters
        ----------
        table_name : str, e.g. "T20304"
        frequency : "M" (monthly) or "Q" (quarterly)
        year : "LAST5" or "2020,2021,2022" etc.
        """
        return self._get({
            "DataSetName": "NIPA",
            "TableName": table_name,
            "Frequency": frequency,
            "Year": year,
        })

    def get_pce_history(
        self,
        series: str = "PCE_TOTAL",
        years: int = 5,
    ) -> pd.Series:
        """Return PCE price index monthly series as pd.Series.

        Returns empty Series if key is missing or request fails.
        """
        spec = BEA_PCE_LINES.get(series.upper())
        if spec is None:
            raise KeyError(f"Unknown BEA PCE series: '{series}'. Known: {sorted(BEA_PCE_LINES)}")

        year_param = ",".join(str(y) for y in range(
            datetime.now().year - years, datetime.now().year + 1
        ))

        raw = self.get_nipa_table(spec["TableName"], frequency="M", year=year_param)
        if raw is None:
            return pd.Series(name=series, dtype=float)

        try:
            rows = raw["BEAAPI"]["Results"]["Data"]
            line_num = spec["LineNumber"]
            data = {}
            for row in rows:
                if str(row.get("LineNumber")) == line_num:
                    period = row.get("TimePeriod", "")  # e.g. "2026M10"
                    val_str = row.get("DataValue", "").replace(",", "")
                    if val_str and period:
                        try:
                            data[period] = float(val_str)
                        except ValueError:
                            pass
            s = pd.Series(data, name=series, dtype=float)
            return s.sort_index()
        except (KeyError, TypeError) as exc:
            logger.warning("BEAClient: failed to parse PCE response: %s", exc)
            return pd.Series(name=series, dtype=float)

    def get_gdp_history(self, years: int = 10) -> pd.Series:
        """Return real GDP YoY growth as quarterly pd.Series."""
        spec = BEA_GDP_LINES["REAL_GDP_YOY"]
        year_param = ",".join(str(y) for y in range(
            datetime.now().year - years, datetime.now().year + 1
        ))
        raw = self.get_nipa_table(spec["TableName"], frequency="Q", year=year_param)
        if raw is None:
            return pd.Series(name="REAL_GDP_YOY", dtype=float)

        try:
            rows = raw["BEAAPI"]["Results"]["Data"]
            line_num = spec["LineNumber"]
            data = {}
            for row in rows:
                if str(row.get("LineNumber")) == line_num:
                    period = row.get("TimePeriod", "")
                    val_str = row.get("DataValue", "").replace(",", "")
                    if val_str and period:
                        try:
                            data[period] = float(val_str)
                        except ValueError:
                            pass
            return pd.Series(data, name="REAL_GDP_YOY", dtype=float).sort_index()
        except (KeyError, TypeError) as exc:
            logger.warning("BEAClient: failed to parse GDP response: %s", exc)
            return pd.Series(name="REAL_GDP_YOY", dtype=float)
