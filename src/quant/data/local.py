"""Local OHLCV sources: CSV files, resampling, and clearly-labelled synthetic demo data."""
from __future__ import annotations

import json
import logging
import os
import zlib
from pathlib import Path
from typing import IO

import numpy as np
import pandas as pd

from quant.data.outliers import describe_flags, flag_outlier_bars

logger = logging.getLogger(__name__)

OHLCV = ["open", "high", "low", "close", "volume"]
TIME_COLUMNS = ("timestamp", "date", "datetime", "time")
DEMO_SYMBOLS = ["DEMO-A", "DEMO-B", "DEMO-C", "DEMO-D", "DEMO-E", "DEMO-F"]
RESAMPLE_RULES = {"1d": None, "1w": "W-FRI", "1mo": "ME"}


def validate_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Raise on missing columns, NaNs or impossible bars; return df sorted by time."""
    missing = set(OHLCV) - set(df.columns)
    if missing:
        raise ValueError(f"missing columns {sorted(missing)}")
    if df.empty:
        raise ValueError("no rows")
    if df[OHLCV].isna().any().any():
        raise ValueError("NaN values in OHLCV columns")
    body_high = df[["open", "close"]].max(axis=1)
    body_low = df[["open", "close"]].min(axis=1)
    bad = (df["high"] < body_high) | (df["low"] > body_low) | (df["volume"] < 0)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} bars violate high/low/volume rules "
                         f"(first at {df.index[bad][0]})")
    if df.index.has_duplicates:
        raise ValueError("duplicate timestamps")
    return df.sort_index()


HISTORY_START_FILE = "history_start.json"


def _history_start(source) -> pd.Timestamp | None:
    """MP-025: an optional `history_start.json` next to the CSV ({"QBTS": {"start": "2022-08-08", ...}})
    drops bars before that date, e.g. a SPAC shell's trading before the merged company existed. The raw
    CSV itself is never modified. Only path sources are checked."""
    if not isinstance(source, (str, os.PathLike)):
        return None
    path = Path(source)
    cfg_file = path.parent / HISTORY_START_FILE
    if not cfg_file.is_file():
        return None
    try:
        entry = json.loads(cfg_file.read_text(encoding="utf-8")).get(path.stem.upper())
        start = entry.get("start") if isinstance(entry, dict) else entry
        return pd.Timestamp(start) if start else None
    except (OSError, ValueError, AttributeError):
        return None


def load_ohlcv_csv(source: str | IO) -> pd.DataFrame:
    """Read an OHLCV CSV (any column case; time column named date/timestamp/datetime/time)."""
    start = _history_start(source)
    df = pd.read_csv(source)
    df.columns = [str(c).strip().lower() for c in df.columns]
    time_col = next((c for c in TIME_COLUMNS if c in df.columns), None)
    if time_col is None:
        raise ValueError(f"no time column found (expected one of {TIME_COLUMNS})")
    df[time_col] = pd.to_datetime(df[time_col])
    df = df.set_index(time_col)
    df.index.name = "timestamp"
    present = [c for c in OHLCV if c in df.columns]
    df[present] = df[present].apply(pd.to_numeric, errors="coerce")
    if start is not None:
        cut = start.tz_localize(df.index.tz) if (df.index.tz is not None and start.tzinfo is None) else start
        df = df[df.index >= cut]
    df = validate_ohlcv(df)[OHLCV]
    # MP-036: bad ticks are FLAGGED (kept as they are): the list travels in df.attrs and is logged once.
    flags = flag_outlier_bars(df)
    df.attrs["outlier_bars"] = flags.to_dict("records")     # plain list: a DataFrame inside attrs breaks pandas ops
    if len(flags):
        logger.warning("%s: %d outlier bar(s) flagged (kept): %s", getattr(source, "name", None) or source,
                       len(flags), "; ".join(describe_flags(flags)))
    return df


def resample_ohlcv(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Aggregate daily bars to weekly ('1w') or monthly ('1mo'); '1d' is returned as is."""
    if timeframe not in RESAMPLE_RULES:
        raise ValueError(f"cannot resample to '{timeframe}', expected one of {list(RESAMPLE_RULES)}")
    rule = RESAMPLE_RULES[timeframe]
    if rule is None:
        return df
    out = df[OHLCV].resample(rule).agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    return out.dropna(subset=["open"])


def demo_ohlcv(symbol: str, n: int = 750, end: str = "2026-11-13") -> pd.DataFrame:
    """SYNTHETIC bars for trying the platform without API keys — not market data.

    Deterministic per symbol: a random walk with alternating drift regimes and
    volatility clustering. Never use it to draw conclusions about a real stock.
    """
    rng = np.random.default_rng(zlib.crc32(symbol.encode()))
    drift = np.empty(n)
    i = 0
    while i < n:
        length = int(rng.integers(60, 180))
        drift[i:i + length] = rng.choice([0.0012, 0.0003, -0.0009])
        i += length
    vol = np.empty(n)
    vol[0] = 0.014
    shocks = rng.normal(0, 1, n)
    for t in range(1, n):
        vol[t] = np.sqrt(0.000008 + 0.86 * vol[t - 1] ** 2
                         + 0.10 * (vol[t - 1] * shocks[t - 1]) ** 2)
    close = float(rng.uniform(20, 200)) * np.cumprod(1 + drift + vol * shocks)
    open_ = np.concatenate([[close[0]], close[:-1]]) * (1 + rng.normal(0, 0.003, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.005, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.005, n)))
    volume = rng.lognormal(14.5, 0.4, n).round()
    index = pd.bdate_range(end=end, periods=n, name="timestamp")
    return pd.DataFrame({"open": open_, "high": high, "low": low,
                         "close": close, "volume": volume}, index=index)
