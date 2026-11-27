"""Support and resistance levels from pivot points, clusters, and volume profile."""
from __future__ import annotations

import numpy as np
import pandas as pd

from quant.models.level import Level, LevelKind


def find_levels(
    df: pd.DataFrame,
    tolerance_pct: float = 0.003,
    min_touches: int = 2,
    lookback: int | None = None,
) -> list[Level]:
    """Find support and resistance levels from price action.

    Algorithm:
    1. Collect pivot highs and lows (5-bar fractal)
    2. Cluster pivots within tolerance_pct
    3. Keep clusters with >= min_touches
    4. Score each level by touch count and hold rate
    5. Annotate with Fibonacci confluence

    Returns levels sorted by proximity to current close price.
    """
    source = df.tail(lookback) if lookback else df
    pivots = _pivot_prices(source)
    clusters = _cluster(pivots, tolerance_pct)
    current = float(df["close"].iloc[-1])

    levels: list[Level] = []
    for center, members in clusters.items():
        if len(members) < min_touches:
            continue
        kind      = LevelKind.RESISTANCE if center > current else LevelKind.SUPPORT
        hold_rate = _hold_rate(source, center, kind, tolerance_pct)
        strength  = _strength_label(len(members), hold_rate)
        confluence = _confluence_tags(df, center, tolerance_pct)

        levels.append(Level(
            price=round(center, 4),
            kind=kind,
            touches=len(members),
            hold_rate=round(hold_rate, 3),
            strength=strength,
            confluence=confluence,
        ))

    levels.sort(key=lambda lv: abs(lv.price - current))
    return levels


def nearest_support(df: pd.DataFrame, **kwargs) -> Level | None:
    """Return the nearest support level below the current price."""
    levels = find_levels(df, **kwargs)
    supports = [lv for lv in levels if lv.kind == LevelKind.SUPPORT]
    return supports[0] if supports else None


def nearest_resistance(df: pd.DataFrame, **kwargs) -> Level | None:
    """Return the nearest resistance level above the current price."""
    levels = find_levels(df, **kwargs)
    resistances = [lv for lv in levels if lv.kind == LevelKind.RESISTANCE]
    return resistances[0] if resistances else None


# ── Internal helpers ──────────────────────────────────────────────────────────

def _pivot_prices(df: pd.DataFrame, lookback: int = 5) -> np.ndarray:
    """Extract price levels from fractal pivot highs and lows."""
    h = df["high"]
    l = df["low"]
    win = 2 * lookback + 1
    ph = h[h == h.rolling(win, center=True, min_periods=1).max()]
    pl = l[l == l.rolling(win, center=True, min_periods=1).min()]
    return np.concatenate([ph.dropna().values, pl.dropna().values])


def _cluster(prices: np.ndarray, tol: float) -> dict[float, list[float]]:
    """Group nearby prices into clusters."""
    clusters: dict[float, list[float]] = {}
    for p in prices:
        matched = False
        for center in list(clusters):
            if abs(p - center) / (center + 1e-10) <= tol:
                clusters[center].append(p)
                new_center = float(np.mean(clusters[center]))
                clusters[new_center] = clusters.pop(center)
                matched = True
                break
        if not matched:
            clusters[float(p)] = [float(p)]
    return clusters


def _hold_rate(df: pd.DataFrame, level: float, kind: LevelKind, tol: float) -> float:
    """Fraction of times price bounced at this level vs broke through."""
    close  = df["close"].values
    bounces = breaks = 0
    for i in range(1, len(close) - 1):
        if abs(close[i] - level) / (level + 1e-10) <= tol * 3:
            if kind == LevelKind.SUPPORT:
                if close[i + 1] > close[i]: bounces += 1
                else: breaks += 1
            else:
                if close[i + 1] < close[i]: bounces += 1
                else: breaks += 1
    total = bounces + breaks
    return bounces / total if total > 0 else 0.50


def _strength_label(touches: int, hold_rate: float) -> str:
    score = touches + hold_rate * 2
    if score >= 5: return "strong"
    if score >= 3: return "moderate"
    return "weak"


def _confluence_tags(df: pd.DataFrame, level: float, tol: float) -> list[str]:
    """Annotate a level with any indicator confluence (EMA, Fib, etc.)."""
    tags: list[str] = []
    close = df["close"]

    from quant.indicators.trend import ema
    for period in [20, 50, 100, 200]:
        e = ema(close, period)
        if not e.empty and abs(e.iloc[-1] - level) / (level + 1e-10) <= tol * 3:
            tags.append(f"ema{period}")

    from quant.levels.fibonacci import retracements
    swing_high = float(df["high"].tail(100).max())
    swing_low  = float(df["low"].tail(100).min())
    for fib in retracements(swing_high, swing_low):
        if abs(fib.price - level) / (level + 1e-10) <= tol * 2:
            tags.append(fib.label)

    return tags
