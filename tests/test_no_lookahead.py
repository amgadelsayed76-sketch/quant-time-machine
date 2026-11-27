"""No-lookahead bias tests — CRITICAL: must pass before any live deployment."""
import numpy as np
import pandas as pd
import pytest

from quant.indicators.momentum import rsi
from quant.indicators.trend import ema, macd


def _ohlcv(n=100, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 + rng.normal(0, 1, n).cumsum()
    high = close + abs(rng.normal(0, 0.5, n))
    low = close - abs(rng.normal(0, 0.5, n))
    idx = pd.date_range("2023-01-01", periods=n, freq="B")
    return pd.DataFrame({"open": close, "high": high, "low": low, "close": close,
                          "volume": rng.integers(1000, 5000, n)}, index=idx)


def test_ema_does_not_use_future_data():
    df = _ohlcv()
    ema_full = ema(df["close"], 20)
    # Corrupt last 10 bars and recompute
    df2 = df.copy()
    df2.loc[df2.index[-10:], "close"] = 999_999.0
    ema_partial = ema(df2["close"], 20)
    # The corruption must be visible in the tail and invisible before it
    assert ema_partial.iloc[-1] != ema_full.iloc[-1]
    pd.testing.assert_series_equal(ema_full.iloc[:-10], ema_partial.iloc[:-10])


def test_rsi_does_not_use_future_data():
    df = _ohlcv()
    rsi_full = rsi(df["close"], 14)
    df2 = df.copy()
    df2.loc[df2.index[-5:], "close"] = 999_999.0
    rsi_partial = rsi(df2["close"], 14)
    assert rsi_partial.iloc[-1] != rsi_full.iloc[-1]
    pd.testing.assert_series_equal(rsi_full.iloc[:-5], rsi_partial.iloc[:-5])


def test_signal_shift_required():
    """Verify that using shift(1) on signals prevents same-bar entry."""
    df = _ohlcv()
    close = df["close"]
    # Signal at bar N: buying if close crosses above 20-EMA
    e20 = ema(close, 20)
    signal_unshifted = (close > e20).astype(int)
    signal_shifted = signal_unshifted.shift(1).fillna(0).astype(int)

    # First entry with unshifted signal can be bar 0 — lookahead
    # First entry with shifted signal can only be bar 1 or later
    first_unshifted = signal_unshifted[signal_unshifted == 1].index[0] if (signal_unshifted == 1).any() else None
    first_shifted = signal_shifted[signal_shifted == 1].index[0] if (signal_shifted == 1).any() else None

    if first_unshifted is not None and first_shifted is not None:
        assert first_shifted > first_unshifted or first_shifted >= df.index[1]
