"""Signal generators for the strategies in config/strategies.yaml.

Every function is causal: the row at bar N uses data through bar N only, and
returns a frame built by `make_signals` (entry / stop / target / target_rr).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from quant.backtesting.engine import make_signals
from quant.indicators.momentum import rsi
from quant.indicators.trend import ema
from quant.indicators.volatility import atr
from quant.smart_money.bos_choch import confirmed_swing_levels
from quant.smart_money.fvg import find_fvgs
from quant.smart_money.order_blocks import find_order_blocks

StrategyFn = Callable[..., pd.DataFrame]


def trend_pullback(
    df: pd.DataFrame,
    ema_fast: int = 50,
    ema_slow: int = 200,
    rsi_max: float = 40.0,
    rsi_window: int = 5,
    touch_tol: float = 0.01,
    slope_lookback: int = 20,
    atr_mult: float = 2.0,
    reward_risk: float = 2.0,
) -> pd.DataFrame:
    """Hypothesis: in an established uptrend (price above a rising slow EMA),
    a pullback that tags the fast EMA after RSI has cooled off tends to resume
    the trend. Stop: atr_mult x ATR below the close.
    """
    close = df["close"]
    fast, slow = ema(close, ema_fast), ema(close, ema_slow)
    uptrend = (close > slow) & (fast > slow) & (slow > slow.shift(slope_lookback))
    pullback = (df["low"] <= fast * (1 + touch_tol)) & (close > fast)
    cooled = rsi(close, 14).rolling(rsi_window).min() <= rsi_max

    stop = close - atr_mult * atr(df["high"], df["low"], close, 14)
    entry = uptrend & pullback & cooled & stop.notna()
    return make_signals(df.index, entry, stop, target_rr=reward_risk)


def support_bounce(
    df: pd.DataFrame,
    lookback: int = 5,
    touch_tol: float = 0.01,
    rsi_max: float = 70.0,
    atr_buffer: float = 0.5,
    min_reward_risk: float = 2.0,
) -> pd.DataFrame:
    """Hypothesis: a bullish candle that tests the last confirmed swing low and
    closes back above it tends to travel to the last confirmed swing high.
    Stop: below the support; target: that swing high (nearest resistance).
    """
    close = df["close"]
    levels = confirmed_swing_levels(df["high"], df["low"], lookback)
    support, resistance = levels["last_swing_low"], levels["last_swing_high"]

    stop = support - atr_buffer * atr(df["high"], df["low"], close, 14)
    bounce = (df["low"] <= support * (1 + touch_tol)) & (close > support) & (close > df["open"])
    reward_risk = (resistance - close) / (close - stop)
    entry = bounce & (rsi(close, 14) < rsi_max) & (reward_risk >= min_reward_risk)
    return make_signals(df.index, entry, stop, target=resistance)


def smart_money_ob(
    df: pd.DataFrame,
    lookback: int = 5,
    reward_risk: float = 2.5,
    require_fvg: bool = True,
    premium_discount: bool = True,
    atr_buffer: float = 0.25,
    max_age: int = 60,
) -> pd.DataFrame:
    """Hypothesis: the first return to a bullish order block formed before a
    bullish break of structure is defended, especially when the break left a
    fair value gap and price is in the discount half of the dealing range.
    Stop: below the order block.
    """
    close = df["close"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    atr14 = atr(df["high"], df["low"], df["close"], 14).to_numpy()
    levels = confirmed_swing_levels(df["high"], df["low"], lookback)
    equilibrium = ((levels["last_swing_high"] + levels["last_swing_low"]) / 2).to_numpy()

    gap_bars = np.array(
        [g.index for g in find_fvgs(df, include_mitigated=True) if g.direction == "bullish"]
    )
    n = len(df)
    entry = np.zeros(n, dtype=bool)
    stop = np.full(n, np.nan)

    for block in find_order_blocks(df, lookback, include_mitigated=True):
        if block.direction != "bullish":
            continue
        if require_fvg and not (
            (gap_bars >= block.index) & (gap_bars <= block.break_index)
        ).any():
            continue
        window = slice(block.break_index + 1, min(block.break_index + 1 + max_age, n))
        touched = np.flatnonzero(low[window] <= block.top)
        if len(touched) == 0:
            continue
        t = window.start + int(touched[0])
        if close[t] <= block.bottom or np.isnan(atr14[t]) or entry[t]:
            continue
        if premium_discount and not close[t] < equilibrium[t]:
            continue
        entry[t] = True
        stop[t] = block.bottom - atr_buffer * atr14[t]

    return make_signals(df.index, pd.Series(entry, index=df.index),
                        pd.Series(stop, index=df.index), target_rr=reward_risk)


STRATEGIES: dict[str, StrategyFn] = {
    "trend_pullback": trend_pullback,
    "support_bounce": support_bounce,
    "smart_money_ob": smart_money_ob,
}
