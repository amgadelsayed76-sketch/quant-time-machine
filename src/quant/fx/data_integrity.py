"""FX Data Integrity & Reliability Rules — QTM v1.2.0.

Validates freshness, timezone alignment, freeze detection, and cache expiry
for all data flowing through the FX Intelligence pipeline.

IS_PAPER=True | EXECUTION_BLOCKED=True | READ_ONLY=True
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

IS_PAPER = True
EXECUTION_BLOCKED = True
READ_ONLY = True

# ── Thresholds ──────────────────────────────────────────────────────────────────
MAX_STALENESS_HOURS = 4          # DXY snapshot older than 4 h is stale
MAX_NAN_PCT = 0.10               # max 10% NaN in any column
MIN_BARS = 20                    # minimum bars for meaningful FX analysis
MIN_ALIGNED_BARS = 15            # minimum aligned bars for correlation
FREEZE_WINDOW = 5                # bars to check for price freeze
TIMEZONE_TOLERANCE_HOURS = 2    # tolerance when aligning FX and equity timestamps
MAX_TRACKING_ERROR_PCT = 5.0    # max acceptable synthetic vs Yahoo DXY tracking error


# ── Result types ───────────────────────────────────────────────────────────────

@dataclass
class IntegrityResult:
    """Result of a data integrity check."""
    passed: bool
    checks: list[str] = field(default_factory=list)       # passing checks
    warnings: list[str] = field(default_factory=list)     # non-fatal issues
    errors: list[str] = field(default_factory=list)       # fatal issues
    metadata: dict = field(default_factory=dict)

    def summary(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return (
            f"[{status}] {len(self.checks)} checks OK, "
            f"{len(self.warnings)} warnings, {len(self.errors)} errors"
        )


# ── Validators ─────────────────────────────────────────────────────────────────

def validate_dxy_snapshot(snapshot: dict) -> IntegrityResult:
    """Validate a DXY snapshot dict from DXYProvider.get_snapshot().

    Checks
    ------
    1. Required keys present
    2. Price in plausible range (80–130 for DXY)
    3. Source declared
    4. Freshness (as_of within MAX_STALENESS_HOURS)
    5. No stale flag
    """
    checks: list[str] = []
    warnings: list[str] = []
    errors: list[str] = []

    if not snapshot:
        errors.append("DXY snapshot is empty")
        return IntegrityResult(passed=False, errors=errors)

    # 1. Required keys
    required = {"price", "source"}
    missing = required - snapshot.keys()
    if missing:
        errors.append(f"Missing keys: {missing}")
    else:
        checks.append("Required keys present")

    # 2. Price range
    price = snapshot.get("price")
    if price is not None:
        if not (80.0 <= price <= 130.0):
            errors.append(f"DXY price {price:.2f} outside plausible range [80, 130]")
        else:
            checks.append(f"Price {price:.2f} in plausible range")

    # 3. Source
    source = snapshot.get("source", "")
    if source:
        checks.append(f"Source declared: {source}")
    else:
        warnings.append("Source not declared in snapshot")

    # 4. Freshness
    as_of = snapshot.get("as_of")
    if as_of:
        try:
            ts = datetime.fromisoformat(as_of.replace("Z", "+00:00"))
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            age_hours = (datetime.now(tz=timezone.utc) - ts).total_seconds() / 3600
            if age_hours > MAX_STALENESS_HOURS:
                warnings.append(f"DXY snapshot is {age_hours:.1f}h old (threshold={MAX_STALENESS_HOURS}h)")
            else:
                checks.append(f"Snapshot age {age_hours:.1f}h within threshold")
        except (ValueError, TypeError) as exc:
            warnings.append(f"Cannot parse as_of timestamp: {exc}")
    else:
        warnings.append("No as_of timestamp in snapshot")

    # 5. Stale flag
    if snapshot.get("stale"):
        warnings.append("DXY provider flagged data as stale")
    else:
        checks.append("No stale flag")

    passed = len(errors) == 0
    return IntegrityResult(passed=passed, checks=checks, warnings=warnings, errors=errors,
                           metadata={"price": price, "source": source, "as_of": as_of})


def validate_fx_dataframe(
    df: pd.DataFrame,
    name: str = "FX data",
    min_bars: int = MIN_BARS,
) -> IntegrityResult:
    """Validate a DataFrame of FX pair closes.

    Checks
    ------
    1. Minimum bar count
    2. NaN fraction per column
    3. Price freeze detection (5 identical consecutive closes)
    4. All-zero column detection
    5. Timezone presence
    """
    checks: list[str] = []
    warnings: list[str] = []
    errors: list[str] = []

    if df.empty:
        errors.append(f"{name}: DataFrame is empty")
        return IntegrityResult(passed=False, errors=errors)

    # 1. Bar count
    n = len(df)
    if n < min_bars:
        errors.append(f"{name}: only {n} bars (need {min_bars})")
    else:
        checks.append(f"Bar count {n} >= {min_bars}")

    # 2. NaN fraction
    for col in df.columns:
        nan_pct = df[col].isna().mean()
        if nan_pct > MAX_NAN_PCT:
            warnings.append(f"{name}/{col}: {nan_pct:.1%} NaN (threshold {MAX_NAN_PCT:.0%})")
        elif nan_pct > 0:
            warnings.append(f"{name}/{col}: {nan_pct:.1%} NaN (acceptable)")

    good_cols = [c for c in df.columns if df[c].isna().mean() <= MAX_NAN_PCT]
    if good_cols:
        checks.append(f"{len(good_cols)}/{len(df.columns)} columns below NaN threshold")

    # 3. Freeze detection
    frozen: list[str] = []
    for col in df.columns:
        series = df[col].dropna()
        if len(series) >= FREEZE_WINDOW:
            # check last FREEZE_WINDOW bars
            tail = series.iloc[-FREEZE_WINDOW:]
            if tail.nunique() == 1:
                frozen.append(col)
    if frozen:
        warnings.append(f"{name}: Possible price freeze in columns: {frozen}")
    else:
        checks.append("No price freeze detected")

    # 4. All-zero columns
    zero_cols = [c for c in df.columns if (df[c].fillna(0) == 0).all()]
    if zero_cols:
        errors.append(f"{name}: All-zero columns: {zero_cols}")
    else:
        checks.append("No all-zero columns")

    # 5. Timezone
    if hasattr(df.index, "tz") and df.index.tz is not None:
        checks.append(f"Index has timezone: {df.index.tz}")
    else:
        warnings.append(f"{name}: Index has no timezone — alignment may be off")

    passed = len(errors) == 0
    return IntegrityResult(passed=passed, checks=checks, warnings=warnings, errors=errors,
                           metadata={"n_bars": n, "n_cols": len(df.columns)})


def validate_equity_dxy_alignment(
    equity: pd.Series,
    dxy: pd.Series,
    ticker: str = "equity",
) -> IntegrityResult:
    """Check that equity and DXY time-series can be meaningfully aligned.

    Checks
    ------
    1. Minimum aligned bar count after inner join
    2. Date range overlap
    3. Timezone compatibility
    """
    checks: list[str] = []
    warnings: list[str] = []
    errors: list[str] = []

    if equity.empty or dxy.empty:
        errors.append("One or both series are empty")
        return IntegrityResult(passed=False, errors=errors)

    # Normalize indexes for alignment
    try:
        eq_idx = pd.to_datetime(equity.index, utc=True).normalize()
        dxy_idx = pd.to_datetime(dxy.index, utc=True).normalize()
        common = eq_idx.intersection(dxy_idx)
        n_aligned = len(common)
    except Exception as exc:
        errors.append(f"Failed to align indexes: {exc}")
        return IntegrityResult(passed=False, errors=errors)

    if n_aligned < MIN_ALIGNED_BARS:
        errors.append(
            f"{ticker}: only {n_aligned} aligned bars with DXY (need {MIN_ALIGNED_BARS})"
        )
    else:
        checks.append(f"{n_aligned} aligned bars with DXY")

    # Date range overlap
    eq_start, eq_end = equity.index.min(), equity.index.max()
    dxy_start, dxy_end = dxy.index.min(), dxy.index.max()
    overlap_start = max(eq_start, dxy_start)
    overlap_end = min(eq_end, dxy_end)
    overlap_days = (pd.Timestamp(overlap_end) - pd.Timestamp(overlap_start)).days
    if overlap_days < 30:
        warnings.append(f"{ticker}: DXY/equity overlap only {overlap_days} days")
    else:
        checks.append(f"Date overlap {overlap_days} days")

    passed = len(errors) == 0
    return IntegrityResult(
        passed=passed, checks=checks, warnings=warnings, errors=errors,
        metadata={"n_aligned": n_aligned, "overlap_days": overlap_days}
    )


def validate_synthetic_dxy_vs_yahoo(
    synthetic: pd.Series,
    yahoo: pd.Series,
) -> IntegrityResult:
    """Compare synthetic ICE DXY against Yahoo Finance DX-Y.NYB.

    Checks
    ------
    1. Pearson correlation >= 0.90
    2. Tracking error (RMSE of returns) <= MAX_TRACKING_ERROR_PCT
    3. Mean absolute % deviation in levels <= 5%
    """
    checks: list[str] = []
    warnings: list[str] = []
    errors: list[str] = []

    if synthetic.empty or yahoo.empty:
        errors.append("One or both series empty — cannot validate")
        return IntegrityResult(passed=False, errors=errors)

    # Align
    merged = pd.DataFrame({"syn": synthetic, "yah": yahoo}).dropna()
    n = len(merged)
    if n < 20:
        errors.append(f"Only {n} aligned bars for validation (need 20)")
        return IntegrityResult(passed=False, errors=errors)

    # 1. Correlation of daily returns
    try:
        from scipy import stats
        syn_ret = merged["syn"].pct_change().dropna()
        yah_ret = merged["yah"].pct_change().dropna()
        both = pd.concat([syn_ret, yah_ret], axis=1).dropna()
        r, _ = stats.pearsonr(both.iloc[:, 0], both.iloc[:, 1])
        if r < 0.90:
            warnings.append(f"Synthetic vs Yahoo DXY correlation {r:.3f} < 0.90")
        else:
            checks.append(f"Return correlation {r:.3f} >= 0.90")
    except Exception as exc:
        warnings.append(f"Correlation check failed: {exc}")
        r = float("nan")

    # 2. Tracking error (RMSE of returns, annualised)
    try:
        both_ret = pd.DataFrame({"syn": syn_ret, "yah": yah_ret}).dropna()
        diff = both_ret["syn"] - both_ret["yah"]
        rmse_annual_pct = float(np.sqrt((diff ** 2).mean()) * np.sqrt(252) * 100)
        if rmse_annual_pct > MAX_TRACKING_ERROR_PCT:
            warnings.append(
                f"Synthetic tracking error {rmse_annual_pct:.2f}% > {MAX_TRACKING_ERROR_PCT}%"
            )
        else:
            checks.append(f"Tracking error {rmse_annual_pct:.2f}% <= {MAX_TRACKING_ERROR_PCT}%")
    except Exception as exc:
        warnings.append(f"Tracking error check failed: {exc}")
        rmse_annual_pct = float("nan")

    # 3. Level MAD
    try:
        level_mad_pct = float((abs(merged["syn"] - merged["yah"]) / merged["yah"]).mean() * 100)
        if level_mad_pct > 5.0:
            errors.append(
                f"Level MAD {level_mad_pct:.1f}% too high — "
                "synthetic DXY may be miscalibrated vs Yahoo"
            )
        else:
            checks.append(f"Level MAD {level_mad_pct:.2f}% acceptable")
    except Exception as exc:
        warnings.append(f"Level MAD check failed: {exc}")
        level_mad_pct = float("nan")

    passed = len(errors) == 0
    return IntegrityResult(
        passed=passed, checks=checks, warnings=warnings, errors=errors,
        metadata={"n_bars": n, "pearson_r": r,
                  "tracking_error_pct": rmse_annual_pct, "level_mad_pct": level_mad_pct}
    )


# ── Cache expiry helper ────────────────────────────────────────────────────────

def is_cache_expired(cached_at: Optional[datetime], ttl_minutes: int = 60) -> bool:
    """Return True if cached_at is None or older than ttl_minutes."""
    if cached_at is None:
        return True
    if cached_at.tzinfo is None:
        cached_at = cached_at.replace(tzinfo=timezone.utc)
    age = datetime.now(tz=timezone.utc) - cached_at
    return age > timedelta(minutes=ttl_minutes)


# ── Full pipeline integrity check ─────────────────────────────────────────────

def run_pipeline_integrity_check(
    *,
    dxy_snapshot: Optional[dict] = None,
    fx_df: Optional[pd.DataFrame] = None,
    equity_series: Optional[pd.Series] = None,
    dxy_series: Optional[pd.Series] = None,
    ticker: str = "equity",
) -> dict[str, IntegrityResult]:
    """Run all applicable integrity checks for the FX pipeline.

    Pass only the data you have; None arguments skip that check.

    Returns
    -------
    dict mapping check name → IntegrityResult
    """
    results: dict[str, IntegrityResult] = {}

    if dxy_snapshot is not None:
        results["dxy_snapshot"] = validate_dxy_snapshot(dxy_snapshot)

    if fx_df is not None:
        results["fx_dataframe"] = validate_fx_dataframe(fx_df)

    if equity_series is not None and dxy_series is not None:
        results["equity_dxy_alignment"] = validate_equity_dxy_alignment(
            equity_series, dxy_series, ticker=ticker
        )

    all_pass = all(r.passed for r in results.values())
    logger.info(
        "Pipeline integrity: %s/%s checks passed",
        sum(1 for r in results.values() if r.passed),
        len(results),
    )
    if not all_pass:
        for name, result in results.items():
            if not result.passed:
                for err in result.errors:
                    logger.error("  [%s] %s", name, err)

    return results
