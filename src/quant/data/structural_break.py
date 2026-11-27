"""Structural-break and SPAC-phase detector for OHLCV data.

IS_PAPER=True  READ_ONLY=True
RC5 — Section 16 / QTM-009  |  No orders placed, no broker actions taken.

QBTS (D-Wave Quantum) merged with DPCM Capital Acquisition Corp on 2022-08-08.
Bars before that date have SPAC characteristics: price ≈ $9.87 NAV, daily
range < 1%, volume ≈ 82 K shares.  Including them in a backtest or Monte Carlo
simulation inflates the apparent stability of the asset and must be flagged.
"""
from __future__ import annotations

import pandas as pd

# Known hard-coded merger dates for SPAC stocks in our universe.
# Key = ticker, value = ISO date string of the first post-merger trading day.
SPAC_MERGER_DATES: dict[str, str] = {
    "QBTS": "2022-08-08",
}

# Detection thresholds for generic SPAC-phase identification (no ticker needed).
_SPAC_NAV_LOW = 9.50
_SPAC_NAV_HIGH = 10.50
_SPAC_MAX_RANGE_PCT = 0.01   # daily range / close < 1 %
_SPAC_MAX_VOLUME = 500_000   # shares; QBTS pre-merger avg ≈ 82 K


def detect_spac_phase(df: pd.DataFrame, ticker: str | None = None) -> pd.Series:
    """Return a boolean mask of suspected pre-merger SPAC bars.

    Args:
        df: OHLCV DataFrame with at minimum columns: open, high, low, close,
            volume, and a 'timestamp' or DatetimeIndex.
        ticker: Optional ticker symbol.  When provided and the ticker is in
            ``SPAC_MERGER_DATES``, every bar whose timestamp is strictly before
            the merger date is flagged (hard rule, independent of price/volume).
            Generic heuristics run on top of that for any unlabelled bars.

    Returns:
        Boolean Series (same index as ``df``), True = suspected SPAC bar.
    """
    mask = pd.Series(False, index=df.index)

    # ── 1. Hard rule: known merger date ──────────────────────────────────────
    if ticker and ticker.upper() in SPAC_MERGER_DATES:
        cutoff = pd.Timestamp(SPAC_MERGER_DATES[ticker.upper()], tz="UTC")
        ts = _get_timestamps(df)
        if ts is not None:
            mask |= ts < cutoff

    # ── 2. Generic heuristic: NAV price + tiny range + low volume ─────────────
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    near_nav = (close >= _SPAC_NAV_LOW) & (close <= _SPAC_NAV_HIGH)
    tiny_range = ((high - low) / close.clip(lower=1e-9)) < _SPAC_MAX_RANGE_PCT
    low_vol = volume < _SPAC_MAX_VOLUME

    generic_spac = near_nav & tiny_range & low_vol
    mask |= generic_spac

    return mask


def drop_spac_phase(
    df: pd.DataFrame, ticker: str | None = None, *, warn: bool = True
) -> pd.DataFrame:
    """Remove pre-merger SPAC bars and return the cleaned frame.

    Args:
        df: OHLCV DataFrame.
        ticker: Optional ticker for hard-coded cutoff lookup.
        warn: When True, print a warning if any bars are dropped.

    Returns:
        DataFrame with SPAC bars removed and index reset.
    """
    spac_mask = detect_spac_phase(df, ticker=ticker)
    n_spac = int(spac_mask.sum())
    if n_spac > 0 and warn:
        import warnings
        warnings.warn(
            f"QTM-009: dropped {n_spac} suspected pre-merger SPAC bar(s)"
            + (f" for {ticker}" if ticker else "")
            + ".  Results before the merger date are unreliable.",
            UserWarning,
            stacklevel=2,
        )
    return df[~spac_mask].reset_index(drop=True)


# ── helpers ───────────────────────────────────────────────────────────────────

def _get_timestamps(df: pd.DataFrame) -> pd.Series | None:
    """Extract a DatetimeSeries from the frame's timestamp column or index."""
    if "timestamp" in df.columns:
        return pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    if "date" in df.columns:
        return pd.to_datetime(df["date"], utc=True, errors="coerce")
    if isinstance(df.index, pd.DatetimeIndex):
        return df.index.tz_localize("UTC") if df.index.tz is None else df.index.to_series()
    return None
