"""Break of Structure (BOS) and Change of Character (CHoCH) detection."""
from __future__ import annotations

import numpy as np
import pandas as pd


def swing_points(high: pd.Series, low: pd.Series, lookback: int = 5) -> pd.DataFrame:
    """Fractal swing highs and lows, labelled at the bar where they occur.

    A swing at bar i needs bars i-lookback..i+lookback, so it is only *known*
    at bar i+lookback. Use `confirmed_swing_levels` for anything causal.
    """
    win = 2 * lookback + 1
    sh_mask = high == high.rolling(win, center=True, min_periods=win).max()
    sl_mask = low == low.rolling(win, center=True, min_periods=win).min()

    result = pd.DataFrame(index=high.index)
    result["swing_high"] = np.where(sh_mask, high.to_numpy(dtype=float), np.nan)
    result["swing_low"] = np.where(sl_mask, low.to_numpy(dtype=float), np.nan)
    return result


def confirmed_swing_levels(
    high: pd.Series, low: pd.Series, lookback: int = 5
) -> pd.DataFrame:
    """Most recent swing high/low that is already confirmed at each bar.

    Shifted by `lookback` bars (the confirmation delay), so the value at bar N
    depends only on data through bar N.
    """
    swings = swing_points(high, low, lookback)
    return pd.DataFrame({
        "last_swing_high": swings["swing_high"].ffill().shift(lookback),
        "last_swing_low": swings["swing_low"].ffill().shift(lookback),
    })


def market_structure(df: pd.DataFrame, lookback: int = 5) -> pd.DataFrame:
    """BOS / CHoCH events plus the running structure trend (+1, -1, 0 = unknown).

    A close through the last confirmed swing high is a bullish break: BOS when
    the trend was already up (or unknown), CHoCH when it was down. Mirrored for
    bearish breaks. Each swing level can be broken only once.
    """
    levels = confirmed_swing_levels(df["high"], df["low"], lookback)
    close = df["close"].to_numpy(dtype=float)
    sh = levels["last_swing_high"].to_numpy()
    sl = levels["last_swing_low"].to_numpy()

    n = len(df)
    bos_bull = np.zeros(n, dtype=bool)
    bos_bear = np.zeros(n, dtype=bool)
    choch_bull = np.zeros(n, dtype=bool)
    choch_bear = np.zeros(n, dtype=bool)
    trend_arr = np.zeros(n, dtype=int)

    trend = 0
    broken_sh = np.nan
    broken_sl = np.nan
    for i in range(n):
        h, l = sh[i], sl[i]
        if not np.isnan(h) and h != broken_sh and close[i] > h:
            if trend == -1:
                choch_bull[i] = True
            else:
                bos_bull[i] = True
            trend, broken_sh = 1, h
        elif not np.isnan(l) and l != broken_sl and close[i] < l:
            if trend == 1:
                choch_bear[i] = True
            else:
                bos_bear[i] = True
            trend, broken_sl = -1, l
        trend_arr[i] = trend

    return pd.DataFrame({
        "bos_bull": bos_bull,
        "bos_bear": bos_bear,
        "choch_bull": choch_bull,
        "choch_bear": choch_bear,
        "trend": trend_arr,
    }, index=df.index)


def detect(df: pd.DataFrame, lookback: int = 5) -> pd.DataFrame:
    """Bool columns: bos_bull, bos_bear, choch_bull, choch_bear."""
    return market_structure(df, lookback).drop(columns="trend")
