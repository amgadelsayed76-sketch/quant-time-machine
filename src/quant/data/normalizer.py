"""Normalize OHLCV DataFrames from any provider to a common schema."""
from __future__ import annotations

import numpy as np
import pandas as pd

from quant.data.outliers import flag_outlier_bars

REQUIRED_COLS = {"open", "high", "low", "close", "volume"}


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns to lowercase, validate OHLCV integrity, and sort by time."""
    df = df.copy()
    df.columns = df.columns.str.lower()

    # FIX 2026-11-15 (audit MP-003): a frame whose times live in a DatetimeIndex lost them at the final
    # reset_index(drop=True). Keep them as a 'timestamp' column so nothing downstream falls back to row numbers.
    if "timestamp" not in df.columns and isinstance(df.index, pd.DatetimeIndex):
        df = df.rename_axis("timestamp").reset_index()

    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Validate NaN first — before any comparison that would silently fail on NaN
    if df[list(REQUIRED_COLS)].isna().any().any():
        raise ValueError("NaN values found in OHLCV columns")

    _validate_ohlcv(df)

    # Sort by timestamp/date column if present, otherwise leave index order
    time_col = next((c for c in ("timestamp", "date", "datetime") if c in df.columns), None)
    if time_col:
        df = df.sort_values(time_col)
    elif df.index.name in ("timestamp", "date", "datetime"):
        df = df.sort_index()

    df = df.reset_index(drop=True)
    # MP-036: flag (never remove) bad ticks, same rule as the CSV loader.
    df.attrs["outlier_bars"] = flag_outlier_bars(df).to_dict("records")
    return df


def _validate_ohlcv(df: pd.DataFrame) -> None:
    # QTM-017 (Section 16): replaced assert with raise so -O flag never disables validation
    if not (df["high"] >= df["low"]).all():
        raise ValueError("OHLCV integrity: high < low found")
    if not (df["high"] >= df["open"]).all():
        raise ValueError("OHLCV integrity: high < open found")
    if not (df["high"] >= df["close"]).all():
        raise ValueError("OHLCV integrity: high < close found")
    if not (df["low"] <= df["open"]).all():
        raise ValueError("OHLCV integrity: low > open found")
    if not (df["low"] <= df["close"]).all():
        raise ValueError("OHLCV integrity: low > close found")
    if not (df["volume"] >= 0).all():
        raise ValueError("OHLCV integrity: negative volume found")
