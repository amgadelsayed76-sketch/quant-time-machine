"""DataQualityGate — automatic quality checks on OHLCV data.

Every DataFrame that enters backtesting, risk, or macro modules should pass
through the gate first.  The gate is a pure function: it never mutates the
data; it either raises DataQualityError or returns the original frame unchanged.

Checks performed
----------------
1. Not empty / meets minimum row count.
2. Required OHLCV columns are present.
3. NaN fraction in OHLCV columns is below the allowed threshold.
4. No infinite values in numeric columns.
5. OHLC sanity: high >= max(open,close), low <= min(open,close), volume >= 0.
6. Stale-data detection: last bar is not older than ``staleness_hours`` before
   the reference time (default: now).
7. Timezone consistency: index is timezone-aware UTC (or tz-naive, treated as
   UTC with a warning).

Usage
-----
    from quant.data.quality_gate import DataQualityGate

    gate = DataQualityGate()
    df = gate.check(df, symbol="NVDA", provider="yfinance")  # raises on failure
    report = gate.report(df, symbol="NVDA")                  # always returns QualityReport

IS_PAPER = True | READ_ONLY = True
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from quant.data.exceptions import DataQualityError

logger = logging.getLogger(__name__)

OHLCV_COLS = ["open", "high", "low", "close", "volume"]


class QualityReport(BaseModel):
    """Immutable summary of a quality-gate evaluation."""

    model_config = ConfigDict(frozen=True)

    symbol: str
    provider: str
    n_rows: int
    n_ohlcv_cols_present: int
    nan_pct: float                     # fraction of NaN cells in OHLCV
    inf_count: int                     # total Inf cells in numeric columns
    ohlc_violations: int               # bars where OHLC rules are broken
    volume_violations: int             # bars with volume < 0
    staleness_hours: Optional[float]   # None when stale check is skipped
    is_stale: bool
    tz_aware: bool
    passed: bool
    violations: tuple[str, ...]        # empty when passed


class DataQualityGate:
    """Configurable data quality gate.

    Parameters
    ----------
    min_rows:
        Minimum number of rows required (default 10).
    max_nan_pct:
        Maximum allowed fraction of NaN in OHLCV columns (default 0.05 = 5%).
    staleness_hours:
        If the last bar is older than this many hours before ``reference_time``,
        the data is considered stale (default 48 h for daily bars).
        Pass ``None`` to disable the stale check.
    raise_on_failure:
        If True (default), ``check()`` raises DataQualityError; otherwise it
        logs a warning and returns the frame.
    """

    def __init__(
        self,
        min_rows: int = 10,
        max_nan_pct: float = 0.05,
        staleness_hours: Optional[float] = 48.0,
        raise_on_failure: bool = True,
    ) -> None:
        self.min_rows = min_rows
        self.max_nan_pct = max_nan_pct
        self.staleness_hours = staleness_hours
        self.raise_on_failure = raise_on_failure

    # ── Public methods ─────────────────────────────────────────────────────────

    def check(
        self,
        df: pd.DataFrame,
        symbol: str = "unknown",
        provider: str = "unknown",
        reference_time: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """Run all quality checks.  Raises DataQualityError if any check fails
        and raise_on_failure is True; otherwise logs and returns df.
        """
        rpt = self.report(df, symbol=symbol, provider=provider,
                          reference_time=reference_time)
        if not rpt.passed:
            if self.raise_on_failure:
                raise DataQualityError(
                    provider=provider,
                    symbol=symbol,
                    violations=list(rpt.violations),
                )
            logger.warning(
                "[QUALITY_GATE] %s/%s FAILED: %s",
                provider, symbol, rpt.violations,
            )
        return df

    def report(
        self,
        df: pd.DataFrame,
        symbol: str = "unknown",
        provider: str = "unknown",
        reference_time: Optional[datetime] = None,
    ) -> QualityReport:
        """Evaluate quality and return a QualityReport (never raises)."""
        violations: list[str] = []

        # ── 1. Not empty ──────────────────────────────────────────────────────
        n_rows = len(df)
        if n_rows == 0:
            violations.append("DataFrame is empty (0 rows)")
        elif n_rows < self.min_rows:
            violations.append(
                f"only {n_rows} rows; minimum is {self.min_rows}"
            )

        # ── 2. Required columns ───────────────────────────────────────────────
        present_cols = [c for c in OHLCV_COLS if c in df.columns]
        n_ohlcv_cols_present = len(present_cols)
        missing_cols = [c for c in OHLCV_COLS if c not in df.columns]
        if missing_cols:
            violations.append(f"missing columns: {missing_cols}")

        # ── 3. NaN check ──────────────────────────────────────────────────────
        nan_pct = 0.0
        if present_cols and n_rows > 0:
            total_cells = n_rows * len(present_cols)
            nan_cells = int(df[present_cols].isna().sum().sum())
            nan_pct = nan_cells / total_cells
            if nan_pct > self.max_nan_pct:
                violations.append(
                    f"NaN fraction {nan_pct:.1%} exceeds limit {self.max_nan_pct:.1%}"
                    f" ({nan_cells}/{total_cells} cells)"
                )

        # ── 4. Inf check ──────────────────────────────────────────────────────
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        inf_count = 0
        if num_cols and n_rows > 0:
            inf_count = int(np.isinf(df[num_cols].values).sum())
            if inf_count > 0:
                violations.append(f"{inf_count} infinite values in numeric columns")

        # ── 5. OHLC sanity ────────────────────────────────────────────────────
        ohlc_violations = 0
        volume_violations = 0
        if all(c in df.columns for c in ["open", "high", "low", "close"]) and n_rows > 0:
            body_high = df[["open", "close"]].max(axis=1)
            body_low = df[["open", "close"]].min(axis=1)
            bad_ohlc = (df["high"] < body_high - 1e-9) | (df["low"] > body_low + 1e-9)
            ohlc_violations = int(bad_ohlc.sum())
            if ohlc_violations:
                violations.append(
                    f"{ohlc_violations} bars violate OHLC sanity "
                    f"(high < max(o,c) or low > min(o,c))"
                )
        if "volume" in df.columns and n_rows > 0:
            volume_violations = int((df["volume"] < 0).sum())
            if volume_violations:
                violations.append(f"{volume_violations} bars have negative volume")

        # ── 6. Stale data ─────────────────────────────────────────────────────
        is_stale = False
        if self.staleness_hours is not None and n_rows > 0:
            ref = reference_time or datetime.now(timezone.utc)
            last_ts = df.index[-1]
            if isinstance(last_ts, pd.Timestamp):
                if last_ts.tzinfo is None:
                    last_ts = last_ts.tz_localize("UTC")
                last_dt = last_ts.to_pydatetime()
            else:
                last_dt = pd.Timestamp(last_ts, tz="UTC").to_pydatetime()
            if ref.tzinfo is None:
                ref = ref.replace(tzinfo=timezone.utc)
            age_hours = (ref - last_dt).total_seconds() / 3600.0
            if age_hours > self.staleness_hours:
                is_stale = True
                violations.append(
                    f"data is stale: last bar is {age_hours:.1f}h old "
                    f"(limit {self.staleness_hours:.0f}h)"
                )

        # ── 7. Timezone consistency ────────────────────────────────────────────
        tz_aware = False
        if isinstance(df.index, pd.DatetimeIndex):
            tz_aware = df.index.tz is not None
            if not tz_aware:
                logger.warning(
                    "[QUALITY_GATE] %s/%s: DatetimeIndex is tz-naive; "
                    "treating as UTC",
                    provider, symbol,
                )

        passed = len(violations) == 0
        return QualityReport(
            symbol=symbol,
            provider=provider,
            n_rows=n_rows,
            n_ohlcv_cols_present=n_ohlcv_cols_present,
            nan_pct=nan_pct,
            inf_count=inf_count,
            ohlc_violations=ohlc_violations,
            volume_violations=volume_violations,
            staleness_hours=self.staleness_hours,
            is_stale=is_stale,
            tz_aware=tz_aware,
            passed=passed,
            violations=tuple(violations),
        )
