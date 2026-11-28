"""Tests for QTM v1.2.0 FX & DXY Intelligence module.

IS_PAPER=True | EXECUTION_BLOCKED=True | READ_ONLY=True

Coverage:
  - dxy_provider.DXYProvider (Yahoo Finance path, offline mock)
  - dxy_provider.SyntheticDXYProvider (ICE formula)
  - currency_strength.CurrencyStrengthProvider (CSI scoring)
  - dxy_impact.DXYImpactAnalyzer (correlation engine)
  - dxy_signal_engine.DXYSignalEngine (regime classifier)
  - models.py (Pydantic model validation)
"""
from __future__ import annotations

import math
import sys
from datetime import datetime, timezone
from typing import Optional
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

# -- Safety flags must remain True ------------------------------------------------
from quant.fx import IS_PAPER, EXECUTION_BLOCKED, READ_ONLY
from quant.fx.dxy_provider import (
    DXYProvider,
    SyntheticDXYProvider,
    CombinedDXYProvider,
    DataQualityError,
    _apply_ice_formula,
    _rsi,
    _atr,
    _compute_snapshot,
    ICE_WEIGHTS,
    _ICE_EXPONENTS,
    _ICE_MULTIPLIER,
)
from quant.fx.currency_strength import (
    CurrencyStrengthProvider,
    MAJORS,
)
from quant.fx.dxy_impact import (
    DXYImpactAnalyzer,
    _safe_pearsonr,
    _safe_spearmanr,
    _linear_beta,
    _classify_exposure,
    DEFAULT_TICKERS,
)
from quant.fx.dxy_signal_engine import DXYSignalEngine, USDRegime, StockDXYScore


# ─────────────────────────────────────────────────────────────────────────────
# Safety flags
# ─────────────────────────────────────────────────────────────────────────────

class TestSafetyFlags:
    def test_is_paper_true(self):
        assert IS_PAPER is True

    def test_execution_blocked_true(self):
        assert EXECUTION_BLOCKED is True

    def test_read_only_true(self):
        assert READ_ONLY is True


# ─────────────────────────────────────────────────────────────────────────────
# DXY Provider — offline tests with mocked data
# ─────────────────────────────────────────────────────────────────────────────

def _make_dxy_df(n: int = 300, start_price: float = 104.5) -> pd.DataFrame:
    """Generate a synthetic DXY OHLCV DataFrame."""
    idx = pd.date_range("2024-01-02", periods=n, freq="B", tz="UTC")
    np.random.seed(42)
    returns = np.random.normal(0, 0.003, n)
    close = start_price * np.cumprod(1 + returns)
    df = pd.DataFrame({
        "open":   close * (1 - np.abs(np.random.normal(0, 0.001, n))),
        "high":   close * (1 + np.abs(np.random.normal(0, 0.002, n))),
        "low":    close * (1 - np.abs(np.random.normal(0, 0.002, n))),
        "close":  close,
        "volume": np.zeros(n),
    }, index=idx)
    return df


class TestDXYProviderOffline:
    def test_validate_accepts_good_data(self):
        df = _make_dxy_df(300)
        # Should not raise
        DXYProvider._validate(df, source="test")

    def test_validate_rejects_too_few_bars(self):
        df = _make_dxy_df(3)
        with pytest.raises(DataQualityError, match="insufficient"):
            DXYProvider._validate(df, source="test")

    def test_validate_rejects_high_nan(self):
        df = _make_dxy_df(100)
        df.loc[df.index[:10], "close"] = float("nan")
        # 10% NaN — over threshold
        with pytest.raises(DataQualityError, match="NaN"):
            DXYProvider._validate(df, source="test")

    def test_normalise_requires_ohlc_columns(self):
        raw = pd.DataFrame({"Close": [100.0] * 10}, index=pd.date_range("2024-01-01", periods=10))
        with pytest.raises(DataQualityError, match="Missing column"):
            DXYProvider._normalise(raw)

    def test_normalise_drops_dividend_columns(self):
        idx = pd.date_range("2024-01-01", periods=5, tz="UTC")
        raw = pd.DataFrame({
            "Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.5,
            "Volume": 0, "Dividends": 0, "Stock Splits": 0,
        }, index=idx)
        result = DXYProvider._normalise(raw)
        assert "dividends" not in result.columns
        assert "stock splits" not in result.columns

    def test_snapshot_computes_sma_flags(self):
        df = _make_dxy_df(260)
        snap = _compute_snapshot(df, source="test")
        assert "above_sma200" in snap
        assert isinstance(snap.get("above_sma200"), bool)
        assert snap["price"] > 0


class TestICEFormula:
    """The ICE formula must reproduce known DXY values."""

    def test_ice_weights_sum_to_one(self):
        total = sum(ICE_WEIGHTS.values())
        assert abs(total - 1.0) < 1e-6, f"ICE weights sum to {total}, not 1.0"

    def test_ice_formula_gives_realistic_dxy(self):
        """
        With Nov 2026 approximate rates, synthetic DXY should be near ~106.
        (Exact value varies; we just check it is in the realistic range.)
        """
        # Approximate FX rates from MT5 audit (2026-11-27)
        rates = pd.DataFrame({
            "EURUSD": [1.0935],
            "USDJPY": [159.55],
            "GBPUSD": [1.3097],
            "USDCAD": [1.4248],
            "USDSEK": [10.80],   # approximate
            "USDCHF": [0.8362],
        })
        dxy = _apply_ice_formula(rates)
        val = float(dxy.iloc[0])
        assert 95 < val < 125, f"Computed DXY {val:.2f} out of realistic range"

    def test_ice_exponents_match_weights(self):
        """Exponents should have |value| ≈ weight, sign depends on pair direction."""
        for pair, weight in ICE_WEIGHTS.items():
            exp = _ICE_EXPONENTS.get(pair)
            assert exp is not None, f"Missing exponent for {pair}"
            assert abs(abs(exp) - weight) < 1e-6, f"{pair}: |exp|={abs(exp):.4f} != weight={weight:.4f}"


# ─────────────────────────────────────────────────────────────────────────────
# RSI + ATR helpers
# ─────────────────────────────────────────────────────────────────────────────

class TestIndicatorHelpers:
    def test_rsi_range(self):
        prices = pd.Series(np.cumsum(np.random.randn(50)) + 100)
        rsi = _rsi(prices, 14)
        assert rsi is not None
        assert 0 <= rsi <= 100

    def test_rsi_insufficient_data(self):
        prices = pd.Series([100.0, 101.0, 102.0])
        assert _rsi(prices, 14) is None

    def test_atr_returns_positive(self):
        df = _make_dxy_df(50)
        atr = _atr(df["high"], df["low"], df["close"], 14)
        assert atr is not None
        assert atr > 0


# ─────────────────────────────────────────────────────────────────────────────
# Currency Strength Provider — no network
# ─────────────────────────────────────────────────────────────────────────────

class TestCurrencyStrengthOffline:
    def _make_fx_closes(self) -> pd.DataFrame:
        """25 FX pair tickers × 60 bars."""
        tickers = [
            "EURUSD", "GBPUSD", "USDJPY", "USDCAD", "AUDUSD", "NZDUSD", "USDCHF",
            "EURGBP", "EURJPY", "GBPJPY", "CADJPY", "AUDJPY", "NZDJPY",
            "EURCHF", "GBPCHF", "AUDCAD", "AUDNZD", "CADCHF", "NZDCAD", "NZDCHF",
            "EURCAD", "EURAUD", "EURNZD", "GBPCAD", "GBPAUD",
        ]
        idx = pd.date_range("2024-09-01", periods=60, freq="B")
        np.random.seed(123)
        data = {t: np.cumprod(1 + np.random.normal(0, 0.003, 60)) for t in tickers}
        return pd.DataFrame(data, index=idx)

    def test_csi_scores_all_currencies_in_range(self):
        csp = CurrencyStrengthProvider()
        df = self._make_fx_closes()
        csp._cached_df = df
        csp._cached_at = datetime.now(tz=timezone.utc)
        result = csp.get_strength(lookback_bars=20)
        for currency, score in result.scores.items():
            assert 0 <= score <= 100, f"{currency}: score={score} out of [0,100]"

    def test_csi_ranked_has_all_8_currencies(self):
        csp = CurrencyStrengthProvider()
        df = self._make_fx_closes()
        csp._cached_df = df
        csp._cached_at = datetime.now(tz=timezone.utc)
        result = csp.get_strength(lookback_bars=20)
        assert set(result.ranked) == set(MAJORS)

    def test_normalise_to_100_min_is_0_max_is_100(self):
        raw = {"USD": 0.5, "EUR": -0.3, "GBP": 0.1}
        normalised = CurrencyStrengthProvider._normalise_to_100(raw)
        assert normalised["USD"] == 100.0
        assert normalised["EUR"] == 0.0

    def test_usd_label_covers_all_ranges(self):
        from quant.fx.currency_strength import CSIResult
        for score, expected in [(90, "STRONG"), (65, "MODERATELY_STRONG"),
                                 (50, "NEUTRAL"), (30, "MODERATELY_WEAK"), (10, "WEAK")]:
            result = CSIResult(
                scores={"USD": score}, raw_scores={}, ranked=["USD"], usd_rank=1,
                methodology="test", as_of="", n_pairs=0, n_bars=0,
            )
            label = result.usd_label()
            assert label == expected, f"score={score} → {label} (expected {expected})"


# ─────────────────────────────────────────────────────────────────────────────
# DXY Impact Analyzer — statistical helpers
# ─────────────────────────────────────────────────────────────────────────────

class TestDXYImpactHelpers:
    def test_pearsonr_basic(self):
        x = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        y = x * 2 + 1
        r, p = _safe_pearsonr(x, y)
        assert r is not None
        assert abs(r - 1.0) < 1e-6

    def test_pearsonr_anti_correlated(self):
        x = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        y = -x
        r, p = _safe_pearsonr(x, y)
        assert r is not None
        assert abs(r - (-1.0)) < 1e-6

    def test_spearmanr_monotonic(self):
        x = pd.Series([1.0, 4.0, 2.0, 5.0, 3.0])
        y = pd.Series([10.0, 40.0, 20.0, 50.0, 30.0])
        r, _ = _safe_spearmanr(x, y)
        assert r is not None
        assert abs(r - 1.0) < 1e-6

    def test_linear_beta(self):
        x = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        y = x * 0.5
        beta, r2 = _linear_beta(x, y)
        assert beta is not None
        assert abs(beta - 0.5) < 0.01
        assert abs(r2 - 1.0) < 0.01

    def test_classify_exposure_negative(self):
        label, score = _classify_exposure(-0.65, 100)
        assert label == "Negative"
        assert score < 0

    def test_classify_exposure_insufficient_data(self):
        label, score = _classify_exposure(None, 10)
        assert label == "Insufficient Data"
        assert score == 0.0

    def test_classify_exposure_neutral(self):
        label, score = _classify_exposure(0.05, 100)
        assert label == "Neutral"


# ─────────────────────────────────────────────────────────────────────────────
# DXY Signal Engine — offline
# ─────────────────────────────────────────────────────────────────────────────

class TestDXYSignalEngine:
    def _make_snap(self, **kwargs) -> dict:
        defaults = {
            "price": 106.3,
            "change_1d_pct": 0.1,
            "change_1w_pct": 0.8,
            "change_1m_pct": 1.5,
            "rsi_14": 58.0,
            "above_sma20": True,
            "above_sma50": True,
            "above_sma200": True,
            "atr_pct": 0.25,
            "source": "test",
            "as_of": "2026-11-28T12:00:00+00:00",
            "stale": False,
        }
        defaults.update(kwargs)
        return defaults

    def test_strong_bullish_all_positive(self):
        engine = DXYSignalEngine.__new__(DXYSignalEngine)
        snap = self._make_snap()
        from quant.fx.currency_strength import CSIResult
        csi = CSIResult(
            scores={"USD": 85.0}, raw_scores={}, ranked=["USD"], usd_rank=1,
            methodology="test", as_of="", n_pairs=0, n_bars=0,
        )
        score, reasoning, warnings = DXYSignalEngine._score(snap, csi)
        assert score > 0, f"Expected positive score, got {score}"
        regime = DXYSignalEngine._score_to_regime(score)
        # With all bullish factors, should be MODERATE or STRONG BULLISH
        assert regime in ("STRONG_BULLISH", "MODERATE_BULLISH"), f"Got {regime}"

    def test_strong_bearish_all_negative(self):
        snap = self._make_snap(
            above_sma200=False, above_sma50=False, above_sma20=False,
            change_1w_pct=-1.0, change_1m_pct=-2.0, rsi_14=38.0,
        )
        from quant.fx.currency_strength import CSIResult
        csi = CSIResult(
            scores={"USD": 10.0}, raw_scores={}, ranked=["USD", "EUR", "GBP",
            "JPY", "CAD", "AUD", "NZD", "CHF"], usd_rank=8,
            methodology="test", as_of="", n_pairs=0, n_bars=0,
        )
        score, _, _ = DXYSignalEngine._score(snap, csi)
        assert score < 0, f"Expected negative score, got {score}"

    def test_neutral_snap_gives_neutral_regime(self):
        snap = self._make_snap(
            above_sma200=None, above_sma50=None, above_sma20=None,
            change_1w_pct=0.0, change_1m_pct=0.0, rsi_14=50.0,
        )
        score, _, _ = DXYSignalEngine._score(snap, None)
        regime = DXYSignalEngine._score_to_regime(score)
        assert regime == "NEUTRAL"

    def test_score_to_regime_boundaries(self):
        assert DXYSignalEngine._score_to_regime(2.0) == "STRONG_BULLISH"
        assert DXYSignalEngine._score_to_regime(1.5) == "STRONG_BULLISH"
        assert DXYSignalEngine._score_to_regime(0.5) == "MODERATE_BULLISH"
        assert DXYSignalEngine._score_to_regime(0.0) == "NEUTRAL"
        assert DXYSignalEngine._score_to_regime(-0.5) == "NEUTRAL"
        assert DXYSignalEngine._score_to_regime(-1.5) == "MODERATE_BEARISH"
        assert DXYSignalEngine._score_to_regime(-2.0) == "STRONG_BEARISH"

    def test_stock_exposure_favourable(self):
        engine = DXYSignalEngine.__new__(DXYSignalEngine)
        # Bullish USD regime + stock benefits from stronger USD
        regime = USDRegime(
            regime="STRONG_BULLISH", score=1.8, dxy_price=108.0,
            dxy_change_1d=0.1, dxy_change_1w=1.0, dxy_change_1m=2.0,
            rsi_14=62.0, above_sma20=True, above_sma50=True, above_sma200=True,
            atr_pct=0.2, csi_usd_score=85.0, csi_usd_rank=1,
            source="test", as_of="2026-11-28", reasoning=[], warnings=[],
        )
        result = engine.score_stock_exposure("TESTSTOCK", exposure_score=0.6, regime=regime)
        assert result.label == "Favourable"
        assert result.combined_score > 0.5

    def test_stock_exposure_unfavourable(self):
        engine = DXYSignalEngine.__new__(DXYSignalEngine)
        # Bullish USD regime + stock hurt by stronger USD
        regime = USDRegime(
            regime="STRONG_BULLISH", score=1.8, dxy_price=108.0,
            dxy_change_1d=0.1, dxy_change_1w=1.0, dxy_change_1m=2.0,
            rsi_14=62.0, above_sma20=True, above_sma50=True, above_sma200=True,
            atr_pct=0.2, csi_usd_score=85.0, csi_usd_rank=1,
            source="test", as_of="2026-11-28", reasoning=[], warnings=[],
        )
        result = engine.score_stock_exposure("NVDA", exposure_score=-0.6, regime=regime)
        assert result.label == "Unfavourable"
        assert result.combined_score < -0.5


# ─────────────────────────────────────────────────────────────────────────────
# Models — Pydantic validation
# ─────────────────────────────────────────────────────────────────────────────

class TestModels:
    def test_dxy_regime_model(self):
        from quant.fx.models import DXYRegime
        r = DXYRegime(
            regime="NEUTRAL",
            score=0.1,
            dxy_price=104.5,
            dxy_change_1d=0.05,
            dxy_change_1w=0.2,
            dxy_change_1m=0.5,
            rsi_14=51.0,
            above_sma20=True,
            above_sma50=True,
            above_sma200=False,
            atr_pct=0.28,
            source="test",
            as_of="2026-11-28T12:00:00+00:00",
        )
        assert r.regime == "NEUTRAL"
        assert r.score == 0.1

    def test_correlation_cell_model(self):
        from quant.fx.models import CorrelationCell
        c = CorrelationCell(
            ticker="NVDA", window=60, pearson=-0.45, spearman=-0.42,
            beta_to_dxy=-0.8, r_squared=0.20, n_obs=60, p_value=0.001,
            significant=True,
        )
        assert c.ticker == "NVDA"
        assert c.significant is True

    def test_fx_intelligence_report_model(self):
        from quant.fx.models import (
            FXIntelligenceReport, DXYRegime, CurrencyStrengthSnapshot,
        )
        report = FXIntelligenceReport(
            dxy_regime=DXYRegime(
                regime="NEUTRAL", score=0.0, dxy_price=None,
                dxy_change_1d=None, dxy_change_1w=None, dxy_change_1m=None,
                rsi_14=None, above_sma20=None, above_sma50=None, above_sma200=None,
                atr_pct=None, source="test", as_of=None,
            ),
            pairs=[],
            currency_strength=CurrencyStrengthSnapshot(
                scores={"USD": 50.0}, ranked=["USD"], usd_rank=1,
                methodology="test", as_of=None,
            ),
            stock_exposures=[],
            sector_impacts=[],
            scenarios=[],
            data_sources={},
        )
        assert report.dxy_regime.regime == "NEUTRAL"
