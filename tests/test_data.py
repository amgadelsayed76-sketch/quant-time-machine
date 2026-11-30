"""Tests for data normalizer and OHLCV validation."""
import numpy as np
import pandas as pd
import pytest

from quant.data.normalizer import normalize


def _make_df(**kwargs):
    base = {
        "open": [100.0, 101.0, 99.0],
        "high": [105.0, 106.0, 104.0],
        "low": [98.0, 99.0, 97.0],
        "close": [102.0, 103.0, 101.0],
        "volume": [1000, 2000, 1500],
    }
    base.update(kwargs)
    return pd.DataFrame(base)


def test_normalize_valid():
    df = _make_df()
    result = normalize(df)
    assert set(result.columns) >= {"open", "high", "low", "close", "volume"}


def test_normalize_high_lt_low_raises():
    df = _make_df(high=[90.0, 106.0, 104.0])  # first bar: high < low
    with pytest.raises(ValueError):  # QTM-017: raised explicitly so -O never disables it
        normalize(df)


def test_normalize_negative_volume_raises():
    df = _make_df(volume=[-1, 2000, 1500])
    with pytest.raises(ValueError):  # QTM-017: raised explicitly so -O never disables it
        normalize(df)


def test_normalize_nan_raises():
    df = _make_df()
    df.loc[1, "close"] = np.nan
    with pytest.raises(ValueError):
        normalize(df)
