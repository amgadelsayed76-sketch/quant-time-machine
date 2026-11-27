"""Fair Value Gap (FVG / imbalance) detection with partial-fill tracking."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class FairValueGap:
    index: int            # position of the middle (displacement) candle
    confirmed_index: int  # index + 1: the bar whose close completes the gap
    bar_time: object
    direction: str        # "bullish" | "bearish"
    top: float
    bottom: float
    filled_pct: float = 0.0  # 0-1, deepest retrace into the gap so far
    mitigated: bool = False

    @property
    def size(self) -> float:
        return self.top - self.bottom

    @property
    def midpoint(self) -> float:
        return (self.top + self.bottom) / 2


def find_fvgs(
    df: pd.DataFrame,
    min_size_pct: float = 0.001,
    mitigation_pct: float = 0.5,
    include_mitigated: bool = False,
) -> list[FairValueGap]:
    """Fair value gaps as of the last bar of *df*.

    Bullish FVG: low[i+1] > high[i-1]. Bearish FVG: high[i+1] < low[i-1].
    Gaps smaller than `min_size_pct` of price are ignored. A gap is mitigated
    once price has retraced at least `mitigation_pct` of it. A gap only exists
    from `confirmed_index` onward.
    """
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)

    fvgs: list[FairValueGap] = []
    for i in range(1, len(df) - 1):
        if low[i + 1] > high[i - 1]:
            direction, top, bottom = "bullish", low[i + 1], high[i - 1]
        elif high[i + 1] < low[i - 1]:
            direction, top, bottom = "bearish", low[i - 1], high[i + 1]
        else:
            continue
        if (top - bottom) / close[i] < min_size_pct:
            continue

        gap = FairValueGap(
            index=i, confirmed_index=i + 1, bar_time=df.index[i],
            direction=direction, top=float(top), bottom=float(bottom),
        )
        if i + 2 < len(df):
            if direction == "bullish":
                depth = top - low[i + 2:].min()
            else:
                depth = high[i + 2:].max() - bottom
            gap.filled_pct = round(float(min(max(depth / (top - bottom), 0.0), 1.0)), 4)
        gap.mitigated = gap.filled_pct >= mitigation_pct
        fvgs.append(gap)

    return fvgs if include_mitigated else [f for f in fvgs if not f.mitigated]
