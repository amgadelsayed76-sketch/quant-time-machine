"""Stock scanner: one summary row per symbol from the indicator, SMC and strategy engines."""
from __future__ import annotations

import pandas as pd

from quant.backtesting.strategies import STRATEGIES
from quant.indicators.engine import TechnicalAnalysisEngine
from quant.smart_money.engine import SmartMoneyEngine

MIN_BARS = 60
COLUMNS = [
    "symbol", "bars", "close", "change_pct", "rsi14", "atr_pct", "above_ema200",
    "structure", "zone", "bullish_obs", "open_fvgs", "signals", "stop", "note",
]
_TREND = {1: "bullish", -1: "bearish", 0: "unknown"}


def scan_symbol(symbol: str, df: pd.DataFrame) -> dict:
    """Summarise the latest bar. `signals` lists strategies whose entry rule fired on it
    (a fill would be at the next bar's open)."""
    row = dict.fromkeys(COLUMNS)
    row.update(symbol=symbol, bars=len(df), note="")
    if len(df) < MIN_BARS:
        row["note"] = f"needs {MIN_BARS} bars"
        return row

    ta = TechnicalAnalysisEngine().compute_minimal(df)
    last = ta.iloc[-1]
    smc = SmartMoneyEngine().compute(df)

    fired, stop = [], None
    for name, strategy in STRATEGIES.items():
        signal = strategy(df).iloc[-1]
        if signal["entry"]:
            fired.append(name)
            stop = stop if stop is not None else float(signal["stop"])

    row.update(
        close=float(last["close"]),
        change_pct=float(df["close"].pct_change().iloc[-1] * 100),
        rsi14=float(last["rsi14"]),
        atr_pct=float(last["atr14"] / last["close"] * 100),
        above_ema200=bool(last["close"] > last["ema200"]) if pd.notna(last["ema200"]) else None,
        structure=_TREND[smc.trend],
        zone=smc.zone,
        bullish_obs=sum(b.direction == "bullish" for b in smc.order_blocks),
        open_fvgs=len(smc.fvgs),
        signals=", ".join(fired),
        stop=stop,
    )
    return row


def scan(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Scan every symbol; symbols with an active signal come first."""
    rows = []
    for symbol, df in frames.items():
        try:
            rows.append(scan_symbol(symbol, df))
        except ValueError as exc:
            row = dict.fromkeys(COLUMNS)
            row.update(symbol=symbol, bars=len(df), note=str(exc))
            rows.append(row)
    table = pd.DataFrame(rows, columns=COLUMNS)
    order = table["signals"].fillna("").eq("").astype(int)
    return table.iloc[order.argsort(kind="stable")].reset_index(drop=True)
