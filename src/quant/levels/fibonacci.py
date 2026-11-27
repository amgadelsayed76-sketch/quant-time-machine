"""Fibonacci retracement and extension levels with auto swing detection."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

RETRACEMENT_RATIOS = [0.0, 0.236, 0.382, 0.500, 0.618, 0.786, 1.000]
EXTENSION_RATIOS   = [1.272, 1.414, 1.618, 2.000, 2.618]


@dataclass(frozen=True)
class FibLevel:
    ratio: float
    price: float
    label: str
    kind: str  # "retracement" | "extension"


def retracements(swing_high: float, swing_low: float) -> list[FibLevel]:
    """Fibonacci retracement levels from swing_high to swing_low.

    Bullish scenario: price retraces from high, potential support at each level.
    """
    diff = swing_high - swing_low
    return [
        FibLevel(
            ratio=r,
            price=round(swing_high - r * diff, 6),
            label=f"Fib {r:.3f}",
            kind="retracement",
        )
        for r in RETRACEMENT_RATIOS
    ]


def extensions(
    swing_high: float,
    swing_low: float,
    direction: str = "up",
) -> list[FibLevel]:
    """Fibonacci extension targets above swing_high (or below swing_low for 'down')."""
    diff = swing_high - swing_low
    if direction == "up":
        base = swing_low
        return [
            FibLevel(ratio=r, price=round(base + r * diff, 6),
                     label=f"Ext {r:.3f}", kind="extension")
            for r in EXTENSION_RATIOS
        ]
    base = swing_high
    return [
        FibLevel(ratio=r, price=round(base - r * diff, 6),
                 label=f"Ext {r:.3f}", kind="extension")
        for r in EXTENSION_RATIOS
    ]


def auto_fibonacci(
    df: pd.DataFrame,
    lookback: int = 50,
) -> dict[str, list[FibLevel]]:
    """Auto-detect the most recent significant swing and compute Fib levels.

    Uses the highest high and lowest low in the last *lookback* bars.
    Returns {"retracements": [...], "extensions_up": [...], "extensions_down": [...]}.
    """
    window = df.tail(lookback)
    swing_high = float(window["high"].max())
    swing_low  = float(window["low"].min())

    return {
        "swing_high":     swing_high,
        "swing_low":      swing_low,
        "retracements":   retracements(swing_high, swing_low),
        "extensions_up":  extensions(swing_high, swing_low, "up"),
        "extensions_down": extensions(swing_high, swing_low, "down"),
    }


def nearest_fib_level(
    price: float,
    swing_high: float,
    swing_low: float,
    tolerance_pct: float = 0.005,
) -> FibLevel | None:
    """Return the nearest Fibonacci retracement level within tolerance, or None."""
    levels = retracements(swing_high, swing_low)
    for lv in levels:
        if abs(lv.price - price) / price <= tolerance_pct:
            return lv
    return None
