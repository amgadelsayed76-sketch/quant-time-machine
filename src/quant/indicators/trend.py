"""Trend indicators: SMA/EMA 20/50/100/200, MACD, ADX."""
from __future__ import annotations

import numpy as np
import pandas as pd


# ── SMA ───────────────────────────────────────────────────────────────────────

def sma(series: pd.Series, period: int) -> pd.Series:
    """Simple Moving Average — no lookahead, min_periods=period (NaN during warm-up)."""
    return series.rolling(period, min_periods=period).mean().rename(f"sma{period}")


def sma_ribbon(close: pd.Series) -> pd.DataFrame:
    """Return SMA 20/50/100/200 as a DataFrame.

    Usage: df[['sma20','sma50','sma100','sma200']] = sma_ribbon(df['close'])
    """
    return pd.DataFrame({
        "sma20":  sma(close, 20),
        "sma50":  sma(close, 50),
        "sma100": sma(close, 100),
        "sma200": sma(close, 200),
    })


def golden_cross(close: pd.Series) -> pd.Series:
    """Boolean: True when SMA50 crosses above SMA200 (Golden Cross signal, shifted by 1)."""
    s50  = sma(close, 50)
    s200 = sma(close, 200)
    cross = (s50 > s200) & (s50.shift(1) <= s200.shift(1))
    return cross.shift(1).fillna(False).astype(bool).rename("golden_cross")


def death_cross(close: pd.Series) -> pd.Series:
    """Boolean: True when SMA50 crosses below SMA200 (Death Cross signal, shifted by 1)."""
    s50  = sma(close, 50)
    s200 = sma(close, 200)
    cross = (s50 < s200) & (s50.shift(1) >= s200.shift(1))
    return cross.shift(1).fillna(False).astype(bool).rename("death_cross")


# ── EMA ───────────────────────────────────────────────────────────────────────

def ema(series: pd.Series, period: int, min_periods: int | None = None) -> pd.Series:
    """Exponential Moving Average — no lookahead (adjust=False, EWM over past data only)."""
    return series.ewm(span=period, adjust=False, min_periods=min_periods or period).mean()


def ema_ribbon(close: pd.Series) -> pd.DataFrame:
    """Return EMA 20/50/100/200 as a DataFrame.

    Usage: df[['ema20','ema50','ema100','ema200']] = ema_ribbon(df['close'])
    """
    return pd.DataFrame({
        "ema20":  ema(close, 20),
        "ema50":  ema(close, 50),
        "ema100": ema(close, 100),
        "ema200": ema(close, 200),
    })


def ema_slope(series: pd.Series, period: int, lookback: int = 5) -> pd.Series:
    """Annualised % slope of an EMA — positive = rising, negative = falling."""
    e = ema(series, period)
    return (e / e.shift(lookback) - 1) * (252 / lookback)


def ema_above_200(close: pd.Series) -> pd.Series:
    """Boolean: True when price is above EMA200 (trend filter)."""
    return close > ema(close, 200)


# ── MACD ──────────────────────────────────────────────────────────────────────

def macd(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.DataFrame:
    """MACD line, signal line, and histogram.

    Returns DataFrame with columns: macd, signal, histogram.
    Signal bullish cross: histogram changes from negative to positive.
    """
    fast_ema = ema(close, fast)
    slow_ema = ema(close, slow)
    macd_line = fast_ema - slow_ema
    signal_line = ema(macd_line, signal)
    histogram = macd_line - signal_line
    return pd.DataFrame({
        "macd":      macd_line,
        "macd_signal": signal_line,
        "macd_hist": histogram,
    }, index=close.index)


def macd_crossover(close: pd.Series) -> pd.DataFrame:
    """Return bullish/bearish MACD crossover signals (shifted by 1 to avoid lookahead)."""
    m = macd(close)
    hist = m["macd_hist"]
    bull = (hist > 0) & (hist.shift(1) <= 0)
    bear = (hist < 0) & (hist.shift(1) >= 0)
    return pd.DataFrame({"macd_bull_cross": bull, "macd_bear_cross": bear})


# ── ADX ───────────────────────────────────────────────────────────────────────

def adx(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.DataFrame:
    """ADX (Average Directional Index), +DI, -DI.

    ADX > 25 = trending; ADX < 20 = ranging.
    Returns: adx, plus_di, minus_di.
    """
    up   = high.diff()
    down = -low.diff()

    plus_dm  = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)

    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low  - close.shift(1)).abs(),
    ], axis=1).max(axis=1)

    atr_val   = tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    plus_di   = 100 * plus_dm.ewm(alpha=1 / period, adjust=False, min_periods=period).mean() / atr_val
    minus_di  = 100 * minus_dm.ewm(alpha=1 / period, adjust=False, min_periods=period).mean() / atr_val

    dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
          .replace(0, np.nan))
    adx_val = dx.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()

    return pd.DataFrame({
        "adx":      adx_val,
        "plus_di":  plus_di,
        "minus_di": minus_di,
    }, index=high.index)
