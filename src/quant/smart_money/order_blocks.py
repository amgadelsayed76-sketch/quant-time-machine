"""Order block detection: last counter-trend candle before a BOS/CHoCH."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from quant.smart_money.bos_choch import detect as _detect_bos


@dataclass
class OrderBlock:
    index: int          # position of the order-block candle
    break_index: int    # position of the BOS/CHoCH bar that confirmed it
    bar_time: object
    direction: str      # "bullish" | "bearish"
    top: float
    bottom: float
    volume: float = 0.0
    strength: float = 0.0  # 0-1, volume relative to the other blocks found
    mitigated: bool = False

    @property
    def midpoint(self) -> float:
        return (self.top + self.bottom) / 2


def find_order_blocks(
    df: pd.DataFrame,
    lookback: int = 5,
    max_lookback_bars: int = 20,
    include_mitigated: bool = False,
) -> list[OrderBlock]:
    """Order blocks as of the last bar of *df*.

    Bullish OB = last bearish candle before a bullish BOS/CHoCH; bearish OB is
    the mirror. A block is mitigated once price trades back into its zone
    after the confirming break. A block only exists from `break_index` onward,
    so backtests must not use it on earlier bars.
    """
    bos = _detect_bos(df, lookback)
    o = df["open"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    v = df["volume"].to_numpy(dtype=float)

    bull_break = (bos["bos_bull"] | bos["choch_bull"]).to_numpy().nonzero()[0]
    bear_break = (bos["bos_bear"] | bos["choch_bear"]).to_numpy().nonzero()[0]

    blocks: dict[tuple[int, str], OrderBlock] = {}
    for direction, breaks in (("bullish", bull_break), ("bearish", bear_break)):
        for brk in breaks:
            for j in range(brk - 1, max(brk - max_lookback_bars, 0) - 1, -1):
                opposing = c[j] < o[j] if direction == "bullish" else c[j] > o[j]
                if opposing:
                    blocks.setdefault((j, direction), OrderBlock(
                        index=int(j),
                        break_index=int(brk),
                        bar_time=df.index[j],
                        direction=direction,
                        top=float(h[j]),
                        bottom=float(l[j]),
                        volume=float(v[j]),
                    ))
                    break

    result = sorted(blocks.values(), key=lambda b: b.index)
    _normalise_strength(result)
    for b in result:
        after = slice(b.break_index + 1, None)
        if b.direction == "bullish":
            b.mitigated = bool((l[after] <= b.top).any())
        else:
            b.mitigated = bool((h[after] >= b.bottom).any())

    return result if include_mitigated else [b for b in result if not b.mitigated]


def _normalise_strength(blocks: list[OrderBlock]) -> None:
    if not blocks:
        return
    vols = [b.volume for b in blocks]
    vmin, vmax = min(vols), max(vols)
    spread = vmax - vmin
    for b in blocks:
        b.strength = round((b.volume - vmin) / spread, 4) if spread > 0 else 0.5
