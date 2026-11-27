"""Volatility indicators: ATR, Bollinger Bands, Historical Volatility."""
from __future__ import annotations

import numpy as np
import pandas as pd


# ── ATR ───────────────────────────────────────────────────────────────────────

def atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.Series:
    """Average True Range (Wilder's smoothing — no lookahead).

    ATR measures volatility in price units.  Use for stop sizing:
      stop = entry - atr_multiplier * ATR
    """
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low  - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean().rename(f"atr{period}")


def atr_pct(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """ATR as a percentage of close (normalised volatility)."""
    return (atr(high, low, close, period) / close * 100).rename(f"atr{period}_pct")


def stop_distance(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    multiplier: float = 2.0,
    period: int = 14,
) -> pd.Series:
    """Suggested stop distance = ATR × multiplier (dollar amount below entry)."""
    return atr(high, low, close, period) * multiplier


# ── Bollinger Bands ───────────────────────────────────────────────────────────

def bollinger_bands(
    close: pd.Series,
    period: int = 20,
    num_std: float = 2.0,
) -> pd.DataFrame:
    """Bollinger Bands: upper, mid (SMA), lower, width, %B.

    %B > 1 → price above upper band; %B < 0 → price below lower band.
    Width squeeze (narrow band) often precedes a large move.
    """
    mid   = close.rolling(period, min_periods=period).mean()
    std   = close.rolling(period, min_periods=period).std(ddof=0)
    upper = mid + num_std * std
    lower = mid - num_std * std
    width = (upper - lower) / mid.replace(0, float("nan"))
    pct_b = (close - lower) / (upper - lower).replace(0, float("nan"))
    return pd.DataFrame({
        "bb_upper": upper,
        "bb_mid":   mid,
        "bb_lower": lower,
        "bb_width": width,
        "bb_pct_b": pct_b,
    }, index=close.index)


def bb_squeeze(close: pd.Series, period: int = 20, threshold_pct: float = 0.05) -> pd.Series:
    """True when Bollinger Band width is at a 6-month low (squeeze condition)."""
    bb = bollinger_bands(close, period)
    width = bb["bb_width"]
    rolling_min = width.rolling(126, min_periods=20).min()
    return (width <= rolling_min * (1 + threshold_pct)).rename("bb_squeeze")


# ── Historical Volatility ─────────────────────────────────────────────────────

def historical_volatility(
    close: pd.Series,
    period: int = 20,
    annualize: int = 252,
) -> pd.Series:
    """Annualised historical volatility (log-return std × √N).

    Returns decimal (e.g. 0.25 = 25% annual vol).
    """
    log_ret = np.log(close / close.shift(1))
    return (
        log_ret.rolling(period, min_periods=period).std(ddof=1)
        * np.sqrt(annualize)
    ).rename(f"hv{period}")


def volatility_regime(close: pd.Series) -> pd.Series:
    """Classify into 'low' / 'medium' / 'high' vol regime.

    Compares 10-day HV to its 252-day percentile.
    """
    hv10 = historical_volatility(close, 10)
    pct  = hv10.rolling(252, min_periods=63).rank(pct=True)
    regime = pd.cut(
        pct,
        bins=[0, 0.33, 0.67, 1.01],
        labels=["low", "medium", "high"],
        right=False,
    )
    return pd.Series(regime, index=close.index, name="vol_regime")
