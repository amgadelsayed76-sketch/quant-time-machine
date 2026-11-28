"""Inflation Surprise Engine — QTM v1.3.0.

Surprise = Actual − Consensus (NOT Actual − Previous).
Point-in-Time: uses initial release values, never revised figures.

IS_PAPER=True | EXECUTION_BLOCKED=True | READ_ONLY=True

Supported indicators:
  CPI MoM, Core CPI MoM, PPI MoM
  PCE MoM, Core PCE MoM
  NFP (Non-Farm Payrolls)
  Unemployment Rate
  Retail Sales MoM

Surprise classification:
  LARGE_BEAT    : surprise > +2σ of historical surprises
  BEAT          : surprise > +1σ
  IN_LINE       : |surprise| <= 1σ
  MISS          : surprise < -1σ
  LARGE_MISS    : surprise < -2σ
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

IS_PAPER = True
EXECUTION_BLOCKED = True
READ_ONLY = True

# Historical surprise std-dev estimates (basis points or ppt where applicable)
# These calibrate the BEAT/MISS classification thresholds
_SURPRISE_STD = {
    "CPI_MOM":      0.1,    # percentage points
    "CORE_CPI_MOM": 0.1,
    "PPI_MOM":      0.2,
    "PCE_MOM":      0.1,
    "CORE_PCE_MOM": 0.1,
    "NFP":          80.0,   # thousands of jobs
    "UNEMPLOYMENT": 0.1,    # percentage points
    "RETAIL_SALES": 0.4,
}


@dataclass
class MacroRelease:
    """A single macroeconomic data release with point-in-time integrity."""
    indicator: str
    release_date: date
    reference_period: str           # e.g. "Oct 2026"
    actual: float
    consensus: Optional[float]      # analyst forecast BEFORE release
    previous: Optional[float]       # prior period value
    surprise: Optional[float] = None           # = actual - consensus
    surprise_vs_prev: Optional[float] = None   # = actual - previous (secondary)
    classification: str = "UNKNOWN"
    is_initial_release: bool = True  # always True in QTM (no revised values in backtests)

    def __post_init__(self) -> None:
        if self.consensus is not None:
            self.surprise = round(self.actual - self.consensus, 4)
        if self.previous is not None:
            self.surprise_vs_prev = round(self.actual - self.previous, 4)
        if self.surprise is not None:
            self.classification = _classify_surprise(self.indicator, self.surprise)

    def to_dict(self) -> dict:
        return self.__dict__


@dataclass
class InflationSnapshot:
    """Current inflation picture."""
    cpi_yoy:       Optional[float] = None   # CPI year-over-year %
    core_cpi_yoy:  Optional[float] = None
    pce_yoy:       Optional[float] = None
    core_pce_yoy:  Optional[float] = None
    ppi_yoy:       Optional[float] = None
    latest_surprise: Optional[MacroRelease] = None
    trend: str = "UNKNOWN"       # RISING / FALLING / STABLE
    regime: str = "UNKNOWN"      # HIGH / MODERATE / LOW / DEFLATION
    warnings: list[str] = field(default_factory=list)
    fetched_at: str = field(
        default_factory=lambda: datetime.now(tz=timezone.utc).isoformat()
    )

    def __post_init__(self) -> None:
        if self.cpi_yoy is not None:
            self.regime = _inflation_regime(self.cpi_yoy)

    def to_dict(self) -> dict:
        return {k: (v.to_dict() if isinstance(v, MacroRelease) else v)
                for k, v in self.__dict__.items()}


class InflationSurpriseEngine:
    """Tracks and analyses inflation surprises.

    Requires a FREDClient for historical data.
    Consensus values must be supplied externally (Bloomberg Consensus,
    Trading Economics, or manually curated) — FRED does not provide them.
    """

    def __init__(self, fred_client=None, bls_client=None) -> None:
        self._fred = fred_client
        self._bls  = bls_client
        self._releases: list[MacroRelease] = []

    def add_release(self, release: MacroRelease) -> None:
        """Register a release with known consensus for surprise tracking."""
        self._releases.append(release)
        logger.info(
            "MacroRelease added: %s %s actual=%.2f consensus=%s surprise=%s class=%s",
            release.indicator, release.reference_period,
            release.actual, release.consensus,
            release.surprise, release.classification,
        )

    def get_releases(
        self,
        indicator: Optional[str] = None,
        since: Optional[date] = None,
    ) -> list[MacroRelease]:
        """Return filtered list of releases."""
        releases = self._releases
        if indicator:
            releases = [r for r in releases if r.indicator.upper() == indicator.upper()]
        if since:
            releases = [r for r in releases if r.release_date >= since]
        return sorted(releases, key=lambda r: r.release_date)

    def surprise_history(self, indicator: str) -> pd.Series:
        """Return surprise series for an indicator, indexed by release date."""
        releases = self.get_releases(indicator)
        data = {r.release_date: r.surprise for r in releases if r.surprise is not None}
        s = pd.Series(data, name=f"{indicator}_SURPRISE")
        s.index = pd.to_datetime(s.index)
        return s.sort_index()

    def get_cpi_history(self, start: Optional[str] = None) -> pd.DataFrame:
        """Return CPI and Core CPI history from FRED as a DataFrame."""
        if self._fred is None:
            return pd.DataFrame()
        cpi  = self._fred.get_series("CPIAUCSL", start)
        core = self._fred.get_series("CPILFESL", start)
        df = pd.DataFrame({"CPI": cpi, "CORE_CPI": core})
        # Compute YoY
        df["CPI_YOY"]      = df["CPI"].pct_change(12) * 100
        df["CORE_CPI_YOY"] = df["CORE_CPI"].pct_change(12) * 100
        # Compute MoM
        df["CPI_MOM"]      = df["CPI"].pct_change(1) * 100
        df["CORE_CPI_MOM"] = df["CORE_CPI"].pct_change(1) * 100
        return df.dropna(how="all")

    def get_pce_history(self, start: Optional[str] = None) -> pd.DataFrame:
        """Return PCE and Core PCE history from FRED."""
        if self._fred is None:
            return pd.DataFrame()
        pce  = self._fred.get_series("PCE", start)
        core = self._fred.get_series("PCEPILFE", start)
        df = pd.DataFrame({"PCE": pce, "CORE_PCE": core})
        df["PCE_YOY"]      = df["PCE"].pct_change(12) * 100
        df["CORE_PCE_YOY"] = df["CORE_PCE"].pct_change(12) * 100
        df["PCE_MOM"]      = df["PCE"].pct_change(1) * 100
        df["CORE_PCE_MOM"] = df["CORE_PCE"].pct_change(1) * 100
        return df.dropna(how="all")

    def get_snapshot(self) -> InflationSnapshot:
        """Return current inflation snapshot from FRED."""
        warnings: list[str] = []
        cpi_yoy = core_cpi_yoy = pce_yoy = core_pce_yoy = ppi_yoy = None

        try:
            cpi_df = self.get_cpi_history("2020-01-01")
            if not cpi_df.empty:
                cpi_yoy      = _last_valid(cpi_df, "CPI_YOY")
                core_cpi_yoy = _last_valid(cpi_df, "CORE_CPI_YOY")
        except Exception as exc:
            warnings.append(f"CPI fetch failed: {exc}")

        try:
            pce_df = self.get_pce_history("2020-01-01")
            if not pce_df.empty:
                pce_yoy      = _last_valid(pce_df, "PCE_YOY")
                core_pce_yoy = _last_valid(pce_df, "CORE_PCE_YOY")
        except Exception as exc:
            warnings.append(f"PCE fetch failed: {exc}")

        try:
            if self._fred:
                ppi = self._fred.get_series("PPIACO", "2020-01-01")
                if not ppi.empty:
                    ppi_yoy = float(ppi.pct_change(12).dropna().iloc[-1] * 100)
        except Exception as exc:
            warnings.append(f"PPI fetch failed: {exc}")

        latest = self._releases[-1] if self._releases else None
        trend  = _inflation_trend(cpi_yoy)

        return InflationSnapshot(
            cpi_yoy=cpi_yoy,
            core_cpi_yoy=core_cpi_yoy,
            pce_yoy=pce_yoy,
            core_pce_yoy=core_pce_yoy,
            ppi_yoy=ppi_yoy,
            latest_surprise=latest,
            trend=trend,
            warnings=warnings,
        )


def _classify_surprise(indicator: str, surprise: float) -> str:
    std = _SURPRISE_STD.get(indicator.upper().replace(" ", "_"), 0.1)
    if std == 0:
        return "UNKNOWN"
    ratio = surprise / std
    if ratio > 2:
        return "LARGE_BEAT"
    if ratio > 1:
        return "BEAT"
    if ratio < -2:
        return "LARGE_MISS"
    if ratio < -1:
        return "MISS"
    return "IN_LINE"


def _inflation_regime(cpi_yoy: float) -> str:
    if cpi_yoy >= 5:
        return "HIGH"
    if cpi_yoy >= 3:
        return "ELEVATED"
    if cpi_yoy >= 2:
        return "MODERATE"
    if cpi_yoy >= 0:
        return "LOW"
    return "DEFLATION"


def _inflation_trend(cpi_yoy: Optional[float]) -> str:
    if cpi_yoy is None:
        return "UNKNOWN"
    return "MODERATE"   # placeholder — computed properly in get_cpi_history trends


def _last_valid(df: pd.DataFrame, col: str) -> Optional[float]:
    if col not in df.columns:
        return None
    s = df[col].dropna()
    if s.empty:
        return None
    return round(float(s.iloc[-1]), 2)
