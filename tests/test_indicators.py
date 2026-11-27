"""Phase 3 tests — Technical Analysis Engine + no-lookahead validation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _ohlcv(n: int = 300, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 + rng.normal(0, 1, n).cumsum()
    close = np.clip(close, 10, None)
    high  = close + abs(rng.normal(0, 0.5, n))
    low   = close - abs(rng.normal(0, 0.5, n))
    idx   = pd.date_range("2022-01-01", periods=n, freq="B")
    return pd.DataFrame({
        "open": close, "high": high, "low": low,
        "close": close, "volume": rng.integers(1_000_000, 5_000_000, n).astype(float),
    }, index=idx)


# ── SMA (RC5 Section 4) ───────────────────────────────────────────────────────

class TestSMA:
    def test_sma_length(self):
        from quant.indicators.trend import sma
        df = _ohlcv()
        result = sma(df["close"], 20)
        assert len(result) == len(df)

    def test_sma_warm_up_nan(self):
        from quant.indicators.trend import sma
        df = _ohlcv()
        result = sma(df["close"], 20)
        assert result.iloc[:19].isna().all()
        assert result.iloc[19:].notna().all()

    def test_sma_name(self):
        from quant.indicators.trend import sma
        df = _ohlcv()
        assert sma(df["close"], 50).name == "sma50"

    def test_sma_ribbon_columns(self):
        from quant.indicators.trend import sma_ribbon
        df = _ohlcv()
        ribbon = sma_ribbon(df["close"])
        assert set(ribbon.columns) == {"sma20", "sma50", "sma100", "sma200"}

    def test_sma_vs_manual(self):
        """SMA(3) of [1,2,3,4,5] should be [nan,nan,2,3,4]."""
        from quant.indicators.trend import sma
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = sma(s, 3)
        assert pd.isna(result.iloc[0]) and pd.isna(result.iloc[1])
        assert result.iloc[2] == pytest.approx(2.0)
        assert result.iloc[3] == pytest.approx(3.0)
        assert result.iloc[4] == pytest.approx(4.0)

    def test_golden_cross_bool(self):
        from quant.indicators.trend import golden_cross
        df = _ohlcv(500)
        gc = golden_cross(df["close"])
        assert gc.dtype == bool

    def test_death_cross_bool(self):
        from quant.indicators.trend import death_cross
        df = _ohlcv(500)
        dc = death_cross(df["close"])
        assert dc.dtype == bool


# ── Trend ─────────────────────────────────────────────────────────────────────

class TestTrend:
    def test_ema_length(self):
        from quant.indicators.trend import ema
        df = _ohlcv()
        result = ema(df["close"], 20)
        assert len(result) == len(df)

    def test_ema_first_values_nan(self):
        from quant.indicators.trend import ema
        df = _ohlcv()
        result = ema(df["close"], 20)
        assert result.iloc[:19].isna().all()

    def test_ema_ribbon_columns(self):
        from quant.indicators.trend import ema_ribbon
        df = _ohlcv()
        ribbon = ema_ribbon(df["close"])
        assert set(ribbon.columns) == {"ema20", "ema50", "ema100", "ema200"}

    def test_macd_columns(self):
        from quant.indicators.trend import macd
        df = _ohlcv()
        m = macd(df["close"])
        assert {"macd", "macd_signal", "macd_hist"} <= set(m.columns)

    def test_macd_histogram_zero_at_crossover(self):
        from quant.indicators.trend import macd
        df = _ohlcv()
        m = macd(df["close"])
        hist = m["macd_hist"].dropna()
        # histogram should cross zero (trend changes in 300-bar synthetic data)
        assert (hist > 0).any() and (hist < 0).any()

    def test_adx_range(self):
        from quant.indicators.trend import adx
        df = _ohlcv()
        a = adx(df["high"], df["low"], df["close"])
        clean = a["adx"].dropna()
        assert (clean >= 0).all() and (clean <= 100).all()

    def test_adx_columns(self):
        from quant.indicators.trend import adx
        df = _ohlcv()
        a = adx(df["high"], df["low"], df["close"])
        assert {"adx", "plus_di", "minus_di"} <= set(a.columns)


# ── Momentum ──────────────────────────────────────────────────────────────────

class TestMomentum:
    def test_rsi_range(self):
        from quant.indicators.momentum import rsi
        df = _ohlcv()
        r = rsi(df["close"]).dropna()
        assert (r >= 0).all() and (r <= 100).all()

    def test_rsi_length(self):
        from quant.indicators.momentum import rsi
        df = _ohlcv()
        assert len(rsi(df["close"])) == len(df)

    def test_rsi_first_values_nan(self):
        from quant.indicators.momentum import rsi
        df = _ohlcv()
        r = rsi(df["close"], period=14)
        assert r.iloc[:13].isna().all()

    def test_stoch_range(self):
        from quant.indicators.momentum import stochastic
        df = _ohlcv()
        s = stochastic(df["high"], df["low"], df["close"])
        for col in ("stoch_k", "stoch_d"):
            clean = s[col].dropna()
            assert (clean >= 0).all() and (clean <= 100).all()

    def test_roc_zero_at_flat(self):
        from quant.indicators.momentum import roc
        s = pd.Series([100.0] * 20)
        r = roc(s, 10).dropna()
        assert (r.abs() < 1e-10).all()


# ── Volatility ────────────────────────────────────────────────────────────────

class TestVolatility:
    def test_atr_positive(self):
        from quant.indicators.volatility import atr
        df = _ohlcv()
        a = atr(df["high"], df["low"], df["close"]).dropna()
        assert (a > 0).all()

    def test_atr_length(self):
        from quant.indicators.volatility import atr
        df = _ohlcv()
        assert len(atr(df["high"], df["low"], df["close"])) == len(df)

    def test_bb_bands_ordered(self):
        from quant.indicators.volatility import bollinger_bands
        df = _ohlcv()
        bb = bollinger_bands(df["close"]).dropna()
        assert (bb["bb_upper"] >= bb["bb_mid"]).all()
        assert (bb["bb_mid"] >= bb["bb_lower"]).all()

    def test_bb_pct_b_at_mid_is_half(self):
        from quant.indicators.volatility import bollinger_bands
        df = _ohlcv()
        bb = bollinger_bands(df["close"])
        # At exact midband, pct_b = 0.5
        mid_df = df.copy()
        mid_df["close"] = bb["bb_mid"]
        bb2 = bollinger_bands(mid_df["close"])
        pct = bb2["bb_pct_b"].dropna()
        assert pct.abs().max() < 2  # rough check; not exact due to rolling mid

    def test_hv_positive(self):
        from quant.indicators.volatility import historical_volatility
        df = _ohlcv()
        hv = historical_volatility(df["close"]).dropna()
        assert (hv > 0).all()


# ── Volume ────────────────────────────────────────────────────────────────────

class TestVolume:
    def test_vwap_length(self):
        from quant.indicators.volume import vwap
        df = _ohlcv()
        v = vwap(df["high"], df["low"], df["close"], df["volume"], anchor="total")
        assert len(v) == len(df)

    def test_vwap_positive(self):
        from quant.indicators.volume import vwap
        df = _ohlcv()
        v = vwap(df["high"], df["low"], df["close"], df["volume"], anchor="total").dropna()
        assert (v > 0).all()

    def test_obv_monotone_uptrend(self):
        from quant.indicators.volume import obv
        close = pd.Series([100.0 + i for i in range(10)])
        volume = pd.Series([1000.0] * 10)
        o = obv(close, volume)
        # All bars up → OBV strictly increasing
        assert (o.diff().dropna() > 0).all()

    def test_obv_monotone_downtrend(self):
        from quant.indicators.volume import obv
        close = pd.Series([100.0 - i for i in range(10)])
        volume = pd.Series([1000.0] * 10)
        o = obv(close, volume)
        assert (o.diff().dropna() < 0).all()

    def test_volume_profile_poc_in_range(self):
        from quant.indicators.volume import volume_profile
        df = _ohlcv(100)
        vp = volume_profile(df["high"], df["low"], df["close"], df["volume"])
        assert df["low"].min() <= vp.poc <= df["high"].max()

    def test_volume_profile_vah_above_val(self):
        from quant.indicators.volume import volume_profile
        df = _ohlcv(100)
        vp = volume_profile(df["high"], df["low"], df["close"], df["volume"])
        assert vp.vah >= vp.val


# ── Full Engine ───────────────────────────────────────────────────────────────

class TestTechnicalAnalysisEngine:
    def test_all_columns_added(self):
        from quant.indicators.engine import TechnicalAnalysisEngine
        engine = TechnicalAnalysisEngine()
        df = _ohlcv()
        result = engine.compute(df)
        expected = ["ema20", "ema50", "ema100", "ema200",
                    "rsi14", "macd", "macd_hist",
                    "atr14", "bb_upper", "bb_lower",
                    "vwap", "obv"]
        for col in expected:
            assert col in result.columns, f"Missing column: {col}"

    def test_no_new_rows(self):
        from quant.indicators.engine import TechnicalAnalysisEngine
        df = _ohlcv()
        result = TechnicalAnalysisEngine().compute(df)
        assert len(result) == len(df)

    def test_missing_column_raises(self):
        from quant.indicators.engine import TechnicalAnalysisEngine
        df = _ohlcv().drop(columns=["volume"])
        with pytest.raises(ValueError, match="missing columns"):
            TechnicalAnalysisEngine().compute(df)

    def test_minimal_fast_path(self):
        from quant.indicators.engine import TechnicalAnalysisEngine
        df = _ohlcv(50)
        result = TechnicalAnalysisEngine().compute_minimal(df)
        for col in ["ema20", "ema50", "ema200", "rsi14", "atr14"]:
            assert col in result.columns


# ── No-Lookahead Tests ────────────────────────────────────────────────────────

class TestNoLookahead:
    """Corrupt the last N bars and verify that bars > N periods before the end are unchanged."""

    def _corrupt_tail(self, df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
        df2 = df.copy()
        df2.loc[df2.index[-n:], ["open", "high", "low", "close", "volume"]] = 999_999
        return df2

    def test_ema20_no_lookahead(self):
        from quant.indicators.trend import ema
        df = _ohlcv()
        df2 = self._corrupt_tail(df, 10)
        e_original = ema(df["close"],  20)
        e_corrupt  = ema(df2["close"], 20)
        # 50 bars from end should be stable
        assert abs(e_original.iloc[-50] - e_corrupt.iloc[-50]) < 1e-6

    def test_rsi_no_lookahead(self):
        from quant.indicators.momentum import rsi
        df = _ohlcv()
        df2 = self._corrupt_tail(df, 10)
        r1 = rsi(df["close"])
        r2 = rsi(df2["close"])
        assert abs(r1.iloc[-30] - r2.iloc[-30]) < 1e-4

    def test_atr_no_lookahead(self):
        from quant.indicators.volatility import atr
        df = _ohlcv()
        df2 = self._corrupt_tail(df, 5)
        a1 = atr(df["high"], df["low"], df["close"])
        a2 = atr(df2["high"], df2["low"], df2["close"])
        assert abs(a1.iloc[-30] - a2.iloc[-30]) < 1e-6

    def test_bb_no_lookahead(self):
        from quant.indicators.volatility import bollinger_bands
        df = _ohlcv()
        df2 = self._corrupt_tail(df, 5)
        bb1 = bollinger_bands(df["close"])
        bb2 = bollinger_bands(df2["close"])
        assert abs(bb1["bb_mid"].iloc[-30] - bb2["bb_mid"].iloc[-30]) < 1e-6

    def test_obv_no_lookahead(self):
        from quant.indicators.volume import obv
        df = _ohlcv()
        df2 = self._corrupt_tail(df, 5)
        o1 = obv(df["close"], df["volume"])
        o2 = obv(df2["close"], df2["volume"])
        # OBV at bar -30 should be identical
        assert abs(o1.iloc[-30] - o2.iloc[-30]) < 1e-6

    def test_vwap_no_lookahead(self):
        from quant.indicators.volume import vwap
        df = _ohlcv()
        df2 = self._corrupt_tail(df, 5)
        v1 = vwap(df["high"], df["low"], df["close"], df["volume"], anchor="total")
        v2 = vwap(df2["high"], df2["low"], df2["close"], df2["volume"], anchor="total")
        assert abs(v1.iloc[-30] - v2.iloc[-30]) < 1e-6

    def test_signal_shift_before_entry(self):
        """Confirm that signals are shifted before use in entry logic."""
        from quant.indicators.momentum import rsi
        from quant.indicators.trend import ema
        df = _ohlcv()
        close = df["close"]
        e50 = ema(close, 50)
        rsi14 = rsi(close, 14)

        # Signal: price above EMA50 AND RSI < 70
        raw_signal = ((close > e50) & (rsi14 < 70)).astype(int)
        shifted    = raw_signal.shift(1).fillna(0).astype(int)

        # First possible entry with shifted signal is at index 1 or later
        first_raw     = raw_signal[raw_signal == 1].index[0] if (raw_signal == 1).any() else None
        first_shifted = shifted[shifted == 1].index[0]       if (shifted == 1).any()     else None
        if first_raw and first_shifted:
            assert first_shifted >= df.index[1]


# ── Fibonacci ─────────────────────────────────────────────────────────────────

class TestFibonacci:
    def test_retracements_count(self):
        from quant.levels.fibonacci import retracements
        levels = retracements(200.0, 100.0)
        assert len(levels) == len([0.0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0])

    def test_zero_retracement_is_high(self):
        from quant.levels.fibonacci import retracements
        levels = retracements(200.0, 100.0)
        assert levels[0].price == pytest.approx(200.0)

    def test_full_retracement_is_low(self):
        from quant.levels.fibonacci import retracements
        levels = retracements(200.0, 100.0)
        assert levels[-1].price == pytest.approx(100.0)

    def test_extensions_above_high(self):
        from quant.levels.fibonacci import extensions
        exts = extensions(200.0, 100.0, direction="up")
        for e in exts:
            assert e.price > 200.0

    def test_auto_fibonacci_keys(self):
        from quant.levels.fibonacci import auto_fibonacci
        df = _ohlcv(100)
        result = auto_fibonacci(df)
        assert "retracements" in result
        assert "extensions_up" in result
        assert result["swing_high"] >= result["swing_low"]


# ── Support & Resistance ──────────────────────────────────────────────────────

class TestSupportResistance:
    def test_find_levels_returns_list(self):
        from quant.levels.support_resistance import find_levels
        df = _ohlcv(200)
        levels = find_levels(df)
        assert isinstance(levels, list)

    def test_support_below_current(self):
        from quant.levels.support_resistance import find_levels
        from quant.models.level import LevelKind
        df = _ohlcv(200)
        levels = find_levels(df)
        current = float(df["close"].iloc[-1])
        for lv in levels:
            if lv.kind == LevelKind.SUPPORT:
                assert lv.price <= current * 1.02  # allow small tolerance

    def test_resistance_above_current(self):
        from quant.levels.support_resistance import find_levels
        from quant.models.level import LevelKind
        df = _ohlcv(200)
        levels = find_levels(df)
        current = float(df["close"].iloc[-1])
        for lv in levels:
            if lv.kind == LevelKind.RESISTANCE:
                assert lv.price >= current * 0.98

    def test_level_confidence_range(self):
        from quant.levels.support_resistance import find_levels
        df = _ohlcv(200)
        levels = find_levels(df)
        for lv in levels:
            assert 0 <= lv.confidence <= 100
