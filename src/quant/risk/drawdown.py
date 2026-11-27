"""Drawdown analysis and circuit-breaker checks. Drawdowns are negative fractions."""
from __future__ import annotations

import pandas as pd


def drawdown_series(equity: pd.Series) -> pd.Series:
    peak = equity.cummax()
    return (equity - peak) / peak


def max_drawdown(equity: pd.Series) -> float:
    return float(drawdown_series(equity).min())


def current_drawdown(equity: pd.Series) -> float:
    return float(drawdown_series(equity).iloc[-1])


def should_halt(equity: pd.Series, halt_threshold: float = 0.20) -> bool:
    """True when the current drawdown has reached the halt threshold."""
    return current_drawdown(equity) <= -halt_threshold


def should_half_size(equity: pd.Series, half_threshold: float = 0.10) -> bool:
    """True when the current drawdown has reached the half-size threshold."""
    return current_drawdown(equity) <= -half_threshold


def underwater_periods(equity: pd.Series) -> pd.DataFrame:
    """One row per drawdown: start, end (missing while ongoing), depth, bars underwater."""
    dd = drawdown_series(equity)
    underwater = (dd < 0).to_numpy()
    periods = []
    start = None
    for i, below in enumerate(underwater):
        if below and start is None:
            start = i
        elif not below and start is not None:
            periods.append((start, i, False))
            start = None
    if start is not None:
        periods.append((start, len(dd), True))

    return pd.DataFrame(
        [{
            "start": dd.index[a],
            "end": None if ongoing else dd.index[b],
            "depth": float(dd.iloc[a:b].min()),
            "bars": b - a,
        } for a, b, ongoing in periods],
        columns=["start", "end", "depth", "bars"],
    )
