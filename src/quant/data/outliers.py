"""Bad-tick detection for daily OHLCV bars (MP-036, maintenance 2026-11-15, owner-approved ratio 3.0).

A bar is FLAGGED (never deleted, never changed) when a wick is absurdly far from the candle body:
    high / max(open, close) > ratio     or     min(open, close) / low > ratio
Example: EMPOWER 2025-11-20 open 1.56, high 24.68, low 1.54, close 1.54 -> high ratio 15.8 (a bad print).
On the eight US files in data/raw (about 7,000 bars) the largest ratio is 1.39, so 3.0 flags nothing real.

`mask_outlier_bars` is an explicit, opt-in helper for an analysis that wants the wick clipped to the body. It is
never called by the loader, the review or any engine: the owner decided flag-only by default.
"""
from __future__ import annotations

import pandas as pd

DEFAULT_RATIO = 3.0
FLAG_COLUMNS = ["timestamp", "side", "ratio", "open", "high", "low", "close", "volume"]


def outlier_ratio() -> float:
    """Ratio from config/markets.yaml (data.outlier_wick_ratio); falls back to 3.0."""
    try:
        from quant.config import get_markets_config
        value = float((get_markets_config().get("data") or {}).get("outlier_wick_ratio", DEFAULT_RATIO))
        return value if value > 1.0 else DEFAULT_RATIO
    except Exception:                      # a broken config must never stop a data load
        return DEFAULT_RATIO


def _times(df: pd.DataFrame) -> pd.Index:
    if "timestamp" in df.columns:
        return pd.Index(df["timestamp"])
    return df.index


def flag_outlier_bars(df: pd.DataFrame, ratio: float | None = None) -> pd.DataFrame:
    """Rows whose high/low is more than `ratio` times away from the candle body. Empty frame when none."""
    ratio = outlier_ratio() if ratio is None else ratio
    if df is None or df.empty or not {"open", "high", "low", "close"} <= set(df.columns):
        return pd.DataFrame(columns=FLAG_COLUMNS)
    body_hi = df[["open", "close"]].max(axis=1)
    body_lo = df[["open", "close"]].min(axis=1)
    up = df["high"] / body_hi.where(body_hi > 0)
    down = body_lo / df["low"].where(df["low"] > 0)
    rows = []
    times = _times(df)
    for pos in range(len(df)):
        u, d = up.iloc[pos], down.iloc[pos]
        side = "high" if (u > ratio) and (u >= (d if d == d else 0)) else "low" if d > ratio else None
        if side:
            r = df.iloc[pos]
            rows.append({"timestamp": times[pos], "side": side, "ratio": round(float(u if side == "high" else d), 2),
                         "open": float(r["open"]), "high": float(r["high"]), "low": float(r["low"]),
                         "close": float(r["close"]), "volume": float(r.get("volume", 0.0))})
    return pd.DataFrame(rows, columns=FLAG_COLUMNS)


def describe_flags(flags: pd.DataFrame, limit: int = 5) -> list[str]:
    """Short human lines: '2025-11-20 high x15.8 (O1.56 H24.68 L1.54 C1.54)'."""
    out = []
    for _, r in flags.head(limit).iterrows():
        day = r["timestamp"].date() if hasattr(r["timestamp"], "date") else r["timestamp"]
        out.append(f"{day} {r['side']} x{r['ratio']} (O{r['open']:g} H{r['high']:g} L{r['low']:g} C{r['close']:g})")
    return out


def mask_outlier_bars(df: pd.DataFrame, ratio: float | None = None) -> pd.DataFrame:
    """OPT-IN: copy of `df` with flagged wicks clipped to the candle body (high -> body high, low -> body low).
    Never applied automatically."""
    flags = flag_outlier_bars(df, ratio)
    out = df.copy()
    if flags.empty:
        return out
    times = list(_times(out))
    pos_of = {t: i for i, t in enumerate(times)}
    for _, f in flags.iterrows():
        i = pos_of.get(f["timestamp"])
        if i is None:
            continue
        body_hi, body_lo = max(f["open"], f["close"]), min(f["open"], f["close"])
        if f["side"] == "high":
            out.iloc[i, out.columns.get_loc("high")] = body_hi
        else:
            out.iloc[i, out.columns.get_loc("low")] = body_lo
    return out
