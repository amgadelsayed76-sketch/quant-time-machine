"""OHLCV bar and bar series models."""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

import pandas as pd
from pydantic import BaseModel, field_validator, model_validator


class Timeframe(str, Enum):
    M1 = "1m"
    M5 = "5m"
    M15 = "15m"
    H1 = "1h"
    H4 = "4h"
    D1 = "1d"
    W1 = "1w"
    MN = "1mo"

    @property
    def minutes(self) -> int:
        _map = {"1m": 1, "5m": 5, "15m": 15, "1h": 60,
                "4h": 240, "1d": 1440, "1w": 10080, "1mo": 43200}
        return _map[self.value]


class Bar(BaseModel):
    """Single OHLCV bar."""
    symbol: str
    timeframe: Timeframe
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    vwap: Optional[float] = None
    source: str = "unknown"

    @model_validator(mode="after")
    def validate_ohlcv(self) -> "Bar":
        if self.high < self.low:
            raise ValueError(f"high ({self.high}) < low ({self.low})")
        if self.high < self.open or self.high < self.close:
            raise ValueError("high must be >= open and close")
        if self.low > self.open or self.low > self.close:
            raise ValueError("low must be <= open and close")
        if self.volume < 0:
            raise ValueError("volume cannot be negative")
        return self


class BarSeries(BaseModel):
    """Validated series of bars for a single symbol/timeframe."""
    symbol: str
    timeframe: Timeframe
    bars: list[Bar]
    source: str = "unknown"

    @field_validator("bars")
    @classmethod
    def bars_sorted(cls, v: list[Bar]) -> list[Bar]:
        return sorted(v, key=lambda b: b.timestamp)

    def to_dataframe(self) -> pd.DataFrame:
        rows = [
            {"timestamp": b.timestamp, "open": b.open, "high": b.high,
             "low": b.low, "close": b.close, "volume": b.volume,
             "vwap": b.vwap}
            for b in self.bars
        ]
        df = pd.DataFrame(rows).set_index("timestamp")
        df.index = pd.to_datetime(df.index, utc=True)
        return df

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        symbol: str,
        timeframe: Timeframe,
        source: str = "unknown",
    ) -> "BarSeries":
        # FIX 2026-11-15 (audit MP-003): bar times come from a 'timestamp' column when there is one
        # (provider frames after normalize()) and otherwise from a DatetimeIndex. A plain integer
        # index used to be passed through as a unix time, producing 1970-01-01 bars silently.
        if "timestamp" in df.columns:
            times = pd.to_datetime(df["timestamp"], utc=True)
        elif isinstance(df.index, pd.DatetimeIndex):
            times = pd.Series(df.index, index=df.index)
        else:
            raise ValueError(
                "BarSeries.from_dataframe needs a 'timestamp' column or a DatetimeIndex; "
                f"got an index of type {type(df.index).__name__}"
            )
        bars = [
            Bar(
                symbol=symbol,
                timeframe=timeframe,
                timestamp=times.iloc[pos],
                open=row["open"],
                high=row["high"],
                low=row["low"],
                close=row["close"],
                volume=row["volume"],
                vwap=row.get("vwap"),
                source=source,
            )
            for pos, (_, row) in enumerate(df.iterrows())
        ]
        return cls(symbol=symbol, timeframe=timeframe, bars=bars, source=source)
