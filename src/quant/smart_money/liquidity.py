"""Liquidity pools (equal highs/lows) and liquidity sweeps."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant.smart_money.bos_choch import confirmed_swing_levels, swing_points


@dataclass
class LiquidityPool:
    price: float
    direction: str     # "buy_side" (equal highs) | "sell_side" (equal lows)
    strength: int      # number of separate touches in the cluster
    last_touch: int    # position of the most recent swing in the cluster
    swept: bool = False


@dataclass
class LiquiditySweep:
    index: int
    bar_time: object
    direction: str     # "above" (buy-side taken) | "below" (sell-side taken)
    level: float
    close: float


def find_liquidity_pools(
    df: pd.DataFrame,
    tolerance_pct: float = 0.002,
    min_touches: int = 2,
    lookback: int = 5,
    include_swept: bool = False,
) -> list[LiquidityPool]:
    """Equal-high / equal-low clusters as of the last bar, nearest first.

    Swing highs within `tolerance_pct` of each other form buy-side liquidity;
    swing lows form sell-side liquidity. A pool is swept once price trades
    beyond the cluster after its last touch.
    """
    swings = swing_points(df["high"], df["low"], lookback)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    current = float(df["close"].iloc[-1])

    pools: list[LiquidityPool] = []
    for col, direction in (("swing_high", "buy_side"), ("swing_low", "sell_side")):
        pos = np.flatnonzero(swings[col].notna().to_numpy())
        prices = swings[col].to_numpy()[pos]
        for members in _cluster(prices, tolerance_pct):
            # Swings closer than `lookback` bars are one touch (e.g. a flat two-bar top).
            touches = 1 + int((np.diff(np.sort(pos[members])) > lookback).sum())
            if touches < min_touches:
                continue
            group = prices[members]
            last = int(pos[members].max())
            if direction == "buy_side":
                swept = bool((high[last + 1:] > group.max()).any())
            else:
                swept = bool((low[last + 1:] < group.min()).any())
            pools.append(LiquidityPool(
                price=float(group.mean()), direction=direction,
                strength=touches, last_touch=last, swept=swept,
            ))

    if not include_swept:
        pools = [p for p in pools if not p.swept]
    return sorted(pools, key=lambda p: abs(p.price - current))


def sweep_signals(df: pd.DataFrame, lookback: int = 5) -> pd.DataFrame:
    """Per-bar bool columns sweep_above / sweep_below (causal).

    A sweep is a wick through the last confirmed swing level that closes back
    on the original side of it.
    """
    levels = confirmed_swing_levels(df["high"], df["low"], lookback)
    sh, sl = levels["last_swing_high"], levels["last_swing_low"]
    return pd.DataFrame({
        "sweep_above": ((df["high"] > sh) & (df["close"] < sh)).fillna(False),
        "sweep_below": ((df["low"] < sl) & (df["close"] > sl)).fillna(False),
    })


def find_liquidity_sweeps(df: pd.DataFrame, lookback: int = 5) -> list[LiquiditySweep]:
    """All liquidity sweeps in *df* as a list, oldest first."""
    levels = confirmed_swing_levels(df["high"], df["low"], lookback)
    signals = sweep_signals(df, lookback)
    close = df["close"].to_numpy(dtype=float)

    sweeps: list[LiquiditySweep] = []
    for col, direction, level_col in (
        ("sweep_above", "above", "last_swing_high"),
        ("sweep_below", "below", "last_swing_low"),
    ):
        level = levels[level_col].to_numpy()
        for i in np.flatnonzero(signals[col].to_numpy()):
            sweeps.append(LiquiditySweep(
                index=int(i), bar_time=df.index[i], direction=direction,
                level=float(level[i]), close=float(close[i]),
            ))
    return sorted(sweeps, key=lambda s: s.index)


def _cluster(prices: np.ndarray, tol: float) -> list[np.ndarray]:
    """Group indices of prices lying within `tol` of the group's lowest price."""
    if len(prices) == 0:
        return []
    order = np.argsort(prices)
    groups: list[list[int]] = [[int(order[0])]]
    for idx in order[1:]:
        anchor = prices[groups[-1][0]]
        if (prices[idx] - anchor) / anchor <= tol:
            groups[-1].append(int(idx))
        else:
            groups.append([int(idx)])
    return [np.array(g) for g in groups]
