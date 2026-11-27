"""MP-024 regression tests (maintenance 2026-11-15): VWAP band width and RSI with no losses."""
import numpy as np
import pandas as pd

from quant.indicators import momentum, volume


def _bars(prices, vol=1000.0):
    idx = pd.date_range("2025-01-02", periods=len(prices), freq="D")
    p = pd.Series(prices, index=idx, dtype=float)
    return p + 0.5, p - 0.5, p, pd.Series(vol, index=idx)   # high, low, close, volume


class TestVwapBands:
    def test_band_width_equals_weighted_std_of_typical_price(self):
        rng = np.random.default_rng(7)
        prices = 164 + rng.normal(0, 3, 60)
        h, l, c, v = _bars(prices)
        vb = volume.vwap_bands(h, l, c, v, n_std=1.0)
        typical = (h + l + c) / 3
        expected_std = typical.std(ddof=0)                   # equal volume => plain population std
        got = (vb["vwap_upper"] - vb["vwap"]).iloc[-1]
        assert abs(got - expected_std) < 1e-9

    def test_bands_scale_linearly_with_price(self):
        rng = np.random.default_rng(11)
        base = 50 + rng.normal(0, 2, 40)
        w1 = volume.vwap_bands(*_bars(base))
        w4 = volume.vwap_bands(*_bars(base * 4))
        ratio = ((w4["vwap_upper"] - w4["vwap"]) / (w1["vwap_upper"] - w1["vwap"])).iloc[-1]
        assert abs(ratio - 4.0) < 1e-6                        # the old code scaled by 4**1.5 = 8

    def test_upper_and_lower_are_symmetric_and_ordered(self):
        h, l, c, v = _bars([10, 11, 12, 11, 10, 12, 13, 12])
        vb = volume.vwap_bands(h, l, c, v, n_std=2.0).dropna()
        assert ((vb["vwap_upper"] - vb["vwap"]) - (vb["vwap"] - vb["vwap_lower"])).abs().max() < 1e-9
        assert (vb["vwap_upper"] >= vb["vwap"]).all() and (vb["vwap_lower"] <= vb["vwap"]).all()

    def test_constant_price_has_zero_width(self):
        h, l, c, v = _bars([100.0] * 10)
        vb = volume.vwap_bands(h, l, c, v)
        assert (vb["vwap_upper"] - vb["vwap_lower"]).abs().max() < 1e-9


class TestRsiNoLosses:
    def test_only_gains_gives_100_not_nan(self):
        s = pd.Series(np.arange(1.0, 40.0))
        r = momentum.rsi(s, 14)
        assert r.iloc[-1] == 100.0
        assert not r.iloc[14:].isna().any()

    def test_only_losses_gives_0(self):
        r = momentum.rsi(pd.Series(np.arange(40.0, 1.0, -1.0)), 14)
        assert abs(r.iloc[-1]) < 1e-9

    def test_flat_series_gives_50(self):
        r = momentum.rsi(pd.Series([10.0] * 40), 14)
        assert r.iloc[-1] == 50.0

    def test_warmup_bars_stay_nan_and_normal_series_unchanged(self):
        rng = np.random.default_rng(3)
        s = pd.Series(100 + np.cumsum(rng.normal(0, 1, 80)))
        r = momentum.rsi(s, 14)
        assert r.iloc[:13].isna().all()                       # warm-up (existing behaviour, unchanged)
        assert r.iloc[13:].between(0, 100).all()
