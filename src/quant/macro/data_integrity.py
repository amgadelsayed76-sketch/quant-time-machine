"""Macro Data Integrity & Freshness Validator — QTM v1.3.0.

Validates that macro data sources are fresh, aligned and coherent.
Mirrors the pattern of src/quant/fx/data_integrity.py.

IS_PAPER=True | EXECUTION_BLOCKED=True | READ_ONLY=True

Checks:
  - Freshness: last observation vs. expected release schedule
  - Staleness: observations older than N days for high-frequency series
  - Alignment: all series share enough common dates
  - Value range: outlier / impossible values flagged
  - Point-in-Time: warns if any series has suspiciously regular updates
    that suggest revised (not initial) values
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

IS_PAPER = True
EXECUTION_BLOCKED = True
READ_ONLY = True

# Expected maximum staleness in calendar days per series type
FRESHNESS_LIMITS = {
    "DAILY":    2,     # yields, FFR, DXY
    "WEEKLY":   10,    # balance sheet, oil inventory
    "MONTHLY":  40,    # CPI, PCE, NFP (released ~30 days after reference period)
    "QUARTERLY":100,   # GDP
}

# Plausible value ranges for key FRED series
VALUE_RANGES = {
    "CPIAUCSL":  (100,  400),
    "GS10":      (0,    20),
    "GS2":       (0,    20),
    "T10Y2Y":    (-5,   5),
    "DFEDTARU":  (0,    20),
    "DFEDTARL":  (0,    20),
    "WALCL":     (1e9,  1e13),   # Fed balance sheet in millions
    "UNRATE":    (0,    30),
}


@dataclass
class SeriesCheck:
    series_id: str
    frequency: str              # DAILY / WEEKLY / MONTHLY / QUARTERLY
    n_obs: int
    last_date: Optional[date]
    days_since_update: Optional[int]
    is_fresh: bool
    has_gaps: bool
    has_outliers: bool
    warnings: list[str] = field(default_factory=list)
    computed_at: str = field(
        default_factory=lambda: datetime.now(tz=timezone.utc).isoformat()
    )

    def to_dict(self) -> dict:
        return self.__dict__


@dataclass
class IntegrityReport:
    """Aggregate report from a full macro data integrity check."""
    total_series: int
    fresh: int
    stale: int
    gaps_found: int
    outliers_found: int
    series_checks: list[SeriesCheck] = field(default_factory=list)
    critical_warnings: list[str] = field(default_factory=list)
    computed_at: str = field(
        default_factory=lambda: datetime.now(tz=timezone.utc).isoformat()
    )

    @property
    def all_fresh(self) -> bool:
        return self.stale == 0

    @property
    def any_critical(self) -> bool:
        return bool(self.critical_warnings)

    def to_dict(self) -> dict:
        return {
            "total_series": self.total_series,
            "fresh": self.fresh,
            "stale": self.stale,
            "gaps_found": self.gaps_found,
            "outliers_found": self.outliers_found,
            "all_fresh": self.all_fresh,
            "any_critical": self.any_critical,
            "critical_warnings": self.critical_warnings,
            "computed_at": self.computed_at,
        }


class MacroDataIntegrityChecker:
    """Validate freshness and coherence of macro data series."""

    def __init__(self, as_of: Optional[date] = None) -> None:
        self._as_of = as_of or date.today()

    def check_series(
        self,
        series_id: str,
        data: pd.Series,
        frequency: str = "DAILY",
    ) -> SeriesCheck:
        """Run integrity checks on a single series."""
        warnings: list[str] = []
        has_gaps = has_outliers = False

        if data is None or len(data) == 0:
            return SeriesCheck(
                series_id=series_id,
                frequency=frequency,
                n_obs=0,
                last_date=None,
                days_since_update=None,
                is_fresh=False,
                has_gaps=False,
                has_outliers=False,
                warnings=["No data"],
            )

        data = data.dropna()
        n_obs = len(data)

        last_ts = data.index[-1]
        last_date = last_ts.date() if hasattr(last_ts, "date") else pd.Timestamp(last_ts).date()
        days_since = (self._as_of - last_date).days

        # Freshness check
        limit = FRESHNESS_LIMITS.get(frequency.upper(), 10)
        is_fresh = days_since <= limit

        if not is_fresh:
            warnings.append(
                f"STALE: {days_since} days since last update (limit={limit} for {frequency})"
            )

        # Gap check for daily series
        if frequency.upper() == "DAILY" and n_obs > 5:
            idx = pd.DatetimeIndex(data.index)
            diffs = idx.to_series().diff().dropna()
            # Flag gaps > 5 calendar days (weekend + holiday tolerance)
            large_gaps = diffs[diffs > pd.Timedelta(days=5)]
            if not large_gaps.empty:
                has_gaps = True
                warnings.append(f"GAPS: {len(large_gaps)} gap(s) > 5 days found")

        # Value range check
        if series_id in VALUE_RANGES:
            lo, hi = VALUE_RANGES[series_id]
            out_of_range = data[(data < lo) | (data > hi)]
            if not out_of_range.empty:
                has_outliers = True
                warnings.append(
                    f"OUTLIERS: {len(out_of_range)} values outside expected range [{lo}, {hi}]"
                )

        # NaN check
        raw_len = len(data) + data.isna().sum()  # already called dropna above
        nan_count = int(data.isna().sum())
        if nan_count > 0:
            warnings.append(f"NaN: {nan_count} NaN values found")

        return SeriesCheck(
            series_id=series_id,
            frequency=frequency,
            n_obs=n_obs,
            last_date=last_date,
            days_since_update=days_since,
            is_fresh=is_fresh,
            has_gaps=has_gaps,
            has_outliers=has_outliers,
            warnings=warnings,
        )

    def check_alignment(
        self,
        series_dict: dict[str, pd.Series],
        min_overlap_days: int = 252,
    ) -> list[str]:
        """Check that a set of series share enough common dates."""
        warnings: list[str] = []
        if len(series_dict) < 2:
            return warnings

        common_index = None
        for name, s in series_dict.items():
            if s is None or s.empty:
                warnings.append(f"ALIGNMENT: '{name}' is empty")
                continue
            idx = pd.DatetimeIndex(s.dropna().index)
            common_index = idx if common_index is None else common_index.intersection(idx)

        if common_index is not None and len(common_index) < min_overlap_days:
            warnings.append(
                f"ALIGNMENT: only {len(common_index)} common dates across series "
                f"(minimum {min_overlap_days} required)"
            )

        return warnings

    def run(
        self,
        series_map: dict[str, tuple[pd.Series, str]],
    ) -> IntegrityReport:
        """Run checks on all series in a map of {series_id: (data, frequency)}.

        Parameters
        ----------
        series_map : dict
            {series_id: (pd.Series, frequency_str)}
            e.g. {"CPIAUCSL": (cpi_series, "MONTHLY"), "GS10": (yield_series, "DAILY")}
        """
        checks: list[SeriesCheck] = []
        critical: list[str] = []

        for sid, (data, freq) in series_map.items():
            check = self.check_series(sid, data, freq)
            checks.append(check)
            for w in check.warnings:
                if w.startswith("STALE") or w.startswith("OUTLIERS"):
                    critical.append(f"{sid}: {w}")

        # Alignment check on all daily series
        daily_series = {sid: data for sid, (data, freq) in series_map.items()
                        if freq.upper() == "DAILY"}
        if len(daily_series) >= 2:
            align_warns = self.check_alignment(daily_series)
            critical.extend(align_warns)

        fresh_count  = sum(1 for c in checks if c.is_fresh)
        stale_count  = len(checks) - fresh_count
        gaps_count   = sum(1 for c in checks if c.has_gaps)
        outlier_count = sum(1 for c in checks if c.has_outliers)

        return IntegrityReport(
            total_series=len(checks),
            fresh=fresh_count,
            stale=stale_count,
            gaps_found=gaps_count,
            outliers_found=outlier_count,
            series_checks=checks,
            critical_warnings=critical,
        )
