"""Integration tests for the FX Intelligence bridge — QTM v1.2.0.

All tests are offline (no network calls). External providers are mocked.

IS_PAPER=True | EXECUTION_BLOCKED=True | READ_ONLY=True
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

# ── Safety flags ──────────────────────────────────────────────────────────────

def test_integration_safety_flags():
    from quant.fx import integration
    assert integration.IS_PAPER is True
    assert integration.EXECUTION_BLOCKED is True
    assert integration.READ_ONLY is True


def test_data_integrity_safety_flags():
    from quant.fx import data_integrity
    assert data_integrity.IS_PAPER is True
    assert data_integrity.EXECUTION_BLOCKED is True
    assert data_integrity.READ_ONLY is True


# ── dxy_adjust_returns ────────────────────────────────────────────────────────

class TestDXYAdjustReturns:
    def _returns(self, n: int = 100) -> pd.Series:
        rng = np.random.default_rng(42)
        return pd.Series(rng.normal(0.001, 0.015, n))

    def test_negative_exposure_bullish_regime_shifts_down(self):
        from quant.fx.integration import dxy_adjust_returns
        returns = self._returns()
        adj = dxy_adjust_returns(returns, exposure_score=-0.5, regime_score=1.5)
        # combined = -0.75 → drift = -0.75 * 0.0001 = -0.000075 per bar
        expected_drift = -0.75 * 0.0001
        diff = (adj - returns).mean()
        assert abs(diff - expected_drift) < 1e-10

    def test_positive_exposure_bullish_regime_shifts_up(self):
        from quant.fx.integration import dxy_adjust_returns
        returns = self._returns()
        adj = dxy_adjust_returns(returns, exposure_score=0.6, regime_score=1.0)
        expected_drift = 0.6 * 0.0001
        diff = (adj - returns).mean()
        assert abs(diff - expected_drift) < 1e-10

    def test_zero_regime_no_adjustment(self):
        from quant.fx.integration import dxy_adjust_returns
        returns = self._returns()
        adj = dxy_adjust_returns(returns, exposure_score=-0.8, regime_score=0.0)
        pd.testing.assert_series_equal(adj, returns)

    def test_original_series_not_mutated(self):
        from quant.fx.integration import dxy_adjust_returns
        returns = self._returns()
        original_mean = returns.mean()
        _ = dxy_adjust_returns(returns, exposure_score=-0.5, regime_score=1.5)
        assert returns.mean() == pytest.approx(original_mean)

    def test_custom_scale(self):
        from quant.fx.integration import dxy_adjust_returns
        returns = self._returns()
        scale = 0.001
        adj = dxy_adjust_returns(returns, exposure_score=-1.0, regime_score=2.0, scale=scale)
        expected_drift = -2.0 * scale
        diff = (adj - returns).mean()
        assert abs(diff - expected_drift) < 1e-10


# ── augment_risk_decision ─────────────────────────────────────────────────────

class TestAugmentRiskDecision:
    def _decision(self):
        from quant.risk.engine import TradeDecision
        return TradeDecision(approved=True)

    def test_headwind_adds_warning(self):
        from quant.fx.integration import augment_risk_decision
        d = self._decision()
        result = augment_risk_decision(
            d, ticker="NVDA", exposure_score=-0.5, regime_score=1.5,
            regime_label="MODERATE_BULLISH", exposure_label="Negative"
        )
        assert any("HEADWIND" in w for w in result.warnings)
        assert any("NVDA" in w for w in result.warnings)

    def test_strong_headwind_threshold(self):
        from quant.fx.integration import augment_risk_decision
        d = self._decision()
        augment_risk_decision(
            d, ticker="NVDA", exposure_score=-1.0, regime_score=2.0,
            regime_label="STRONG_BULLISH"
        )
        # combined = -2.0 → STRONG HEADWIND
        assert any("STRONG HEADWIND" in w for w in d.warnings)

    def test_tailwind_adds_warning(self):
        from quant.fx.integration import augment_risk_decision
        d = self._decision()
        result = augment_risk_decision(
            d, ticker="TSM", exposure_score=0.6, regime_score=1.2,
            regime_label="MODERATE_BULLISH"
        )
        assert any("TAILWIND" in w for w in result.warnings)

    def test_neutral_no_warning(self):
        from quant.fx.integration import augment_risk_decision
        d = self._decision()
        result = augment_risk_decision(
            d, ticker="AAPL", exposure_score=0.1, regime_score=0.3,
            regime_label="NEUTRAL"
        )
        # combined = 0.03 → neutral, no warning added
        assert len(result.warnings) == 0

    def test_returns_decision_object(self):
        from quant.fx.integration import augment_risk_decision
        d = self._decision()
        result = augment_risk_decision(
            d, ticker="AMD", exposure_score=-0.4, regime_score=0.8,
            regime_label="MODERATE_BULLISH"
        )
        assert result is d  # in-place modification


# ── RegimeDescriptionWithDXY ─────────────────────────────────────────────────

class TestRegimeDescriptionWithDXY:
    def _close(self, n: int = 300) -> pd.Series:
        rng = np.random.default_rng(42)
        prices = 100 * np.exp(rng.normal(0.0005, 0.015, n).cumsum())
        return pd.Series(prices, name="close")

    def test_describe_regimes_with_dxy_offline(self):
        """describe_regimes_with_dxy returns valid struct even when DXY engine fails."""
        from quant.fx.integration import describe_regimes_with_dxy
        close = self._close()

        # Mock DXYSignalEngine to avoid network
        mock_engine = MagicMock()
        mock_engine.classify.side_effect = RuntimeError("network unavailable")

        result = describe_regimes_with_dxy(close, dxy_engine=mock_engine)
        assert result.directional_label in ("bull", "bear", "sideways")
        assert result.usd_regime == "NEUTRAL"  # fallback when DXY fails
        assert any("DXY classify failed" in r for r in result.usd_regime_reasoning)

    def test_describe_regimes_with_dxy_success(self):
        """describe_regimes_with_dxy enriches base regime with USD dimension."""
        from quant.fx.integration import describe_regimes_with_dxy
        from quant.fx.dxy_signal_engine import USDRegime
        close = self._close()

        fake_regime = USDRegime(
            regime="MODERATE_BULLISH", score=0.8,
            dxy_price=104.5, dxy_change_1d=0.1, dxy_change_1w=0.3,
            dxy_change_1m=0.5, rsi_14=58.0, above_sma20=True,
            above_sma50=True, above_sma200=True, atr_pct=0.25,
            csi_usd_score=70.0, csi_usd_rank=2,
            source="yahoo", as_of="2026-11-28", reasoning=["DXY above SMA-200 (+0.4)"],
            warnings=[],
        )
        mock_engine = MagicMock()
        mock_engine.classify.return_value = fake_regime

        result = describe_regimes_with_dxy(close, dxy_engine=mock_engine)
        assert result.usd_regime == "MODERATE_BULLISH"
        assert result.usd_regime_score == pytest.approx(0.8)
        assert result.usd_as_of == "2026-11-28"


# ── FXIntelligenceSnapshot ────────────────────────────────────────────────────

class TestFXIntelligenceSnapshot:
    def test_snapshot_graceful_failure(self):
        """fx_intelligence_snapshot returns valid struct when both providers fail."""
        from quant.fx.integration import fx_intelligence_snapshot
        # Lazy imports inside the function → patch at source module level
        with patch("quant.fx.dxy_signal_engine.DXYSignalEngine") as mock_dxy, \
             patch("quant.fx.currency_strength.CurrencyStrengthProvider") as mock_csi:
            mock_dxy.return_value.classify.side_effect = RuntimeError("no network")
            mock_csi.return_value.get_strength.side_effect = RuntimeError("no network")

            snap = fx_intelligence_snapshot()

        assert snap.usd_regime == "NEUTRAL"
        assert snap.usd_score == 0.0
        assert snap.csi_scores == {}
        assert len(snap.warnings) >= 2  # one per failing provider

    def test_snapshot_to_dict(self):
        from quant.fx.integration import fx_intelligence_snapshot
        with patch("quant.fx.dxy_signal_engine.DXYSignalEngine") as mock_dxy, \
             patch("quant.fx.currency_strength.CurrencyStrengthProvider") as mock_csi:
            mock_dxy.return_value.classify.side_effect = RuntimeError("no network")
            mock_csi.return_value.get_strength.side_effect = RuntimeError("no network")
            snap = fx_intelligence_snapshot()

        d = snap.to_dict()
        assert isinstance(d, dict)
        assert "usd_regime" in d
        assert "computed_at" in d


# ── Data Integrity ────────────────────────────────────────────────────────────

class TestValidateDXYSnapshot:
    def test_valid_snapshot_passes(self):
        from quant.fx.data_integrity import validate_dxy_snapshot
        snap = {
            "price": 104.52, "source": "yahoo",
            "as_of": datetime.now(tz=timezone.utc).isoformat(),
            "stale": False,
        }
        result = validate_dxy_snapshot(snap)
        assert result.passed
        assert len(result.errors) == 0

    def test_empty_snapshot_fails(self):
        from quant.fx.data_integrity import validate_dxy_snapshot
        result = validate_dxy_snapshot({})
        assert not result.passed

    def test_price_out_of_range_fails(self):
        from quant.fx.data_integrity import validate_dxy_snapshot
        result = validate_dxy_snapshot({"price": 25.0, "source": "yahoo"})
        assert not result.passed
        assert any("plausible range" in e for e in result.errors)

    def test_stale_data_warns(self):
        from quant.fx.data_integrity import validate_dxy_snapshot
        result = validate_dxy_snapshot({
            "price": 104.0, "source": "yahoo",
            "as_of": "2020-01-01T00:00:00+00:00",
            "stale": True,
        })
        assert any("stale" in w.lower() for w in result.warnings)


class TestValidateFXDataFrame:
    def _good_df(self, n: int = 60) -> pd.DataFrame:
        rng = np.random.default_rng(42)
        idx = pd.date_range("2026-01-01", periods=n, freq="B", tz="UTC")
        return pd.DataFrame({"EURUSD": 1.08 + rng.normal(0, 0.005, n),
                              "USDJPY": 155 + rng.normal(0, 1.5, n)}, index=idx)

    def test_good_dataframe_passes(self):
        from quant.fx.data_integrity import validate_fx_dataframe
        df = self._good_df()
        result = validate_fx_dataframe(df)
        assert result.passed

    def test_empty_dataframe_fails(self):
        from quant.fx.data_integrity import validate_fx_dataframe
        result = validate_fx_dataframe(pd.DataFrame())
        assert not result.passed

    def test_too_few_bars_fails(self):
        from quant.fx.data_integrity import validate_fx_dataframe
        df = self._good_df(n=5)
        result = validate_fx_dataframe(df, min_bars=20)
        assert not result.passed

    def test_all_zero_column_fails(self):
        from quant.fx.data_integrity import validate_fx_dataframe
        df = self._good_df()
        df["ZERO"] = 0.0
        result = validate_fx_dataframe(df)
        assert not result.passed


class TestValidateSyntheticVsYahoo:
    def _series(self, n: int = 100, offset: float = 0.0):
        rng = np.random.default_rng(42)
        prices = 104 + offset + rng.normal(0, 0.5, n).cumsum()
        idx = pd.date_range("2026-01-01", periods=n, freq="B")
        return pd.Series(prices, index=idx)

    def test_perfectly_correlated_passes(self):
        from quant.fx.data_integrity import validate_synthetic_dxy_vs_yahoo
        yah = self._series()
        syn = yah + 0.1  # small level offset but identical returns
        result = validate_synthetic_dxy_vs_yahoo(syn, yah)
        assert result.passed

    def test_uncorrelated_has_warnings(self):
        from quant.fx.data_integrity import validate_synthetic_dxy_vs_yahoo
        rng = np.random.default_rng(99)
        idx = pd.date_range("2026-01-01", periods=100, freq="B")
        yah = pd.Series(104 + rng.normal(0, 0.5, 100).cumsum(), index=idx)
        syn = pd.Series(104 + np.random.default_rng(77).normal(0, 0.5, 100).cumsum(),
                         index=idx)
        result = validate_synthetic_dxy_vs_yahoo(syn, yah)
        # Uncorrelated random walks: tracking error likely high → warnings
        assert len(result.warnings) > 0

    def test_empty_series_fails(self):
        from quant.fx.data_integrity import validate_synthetic_dxy_vs_yahoo
        result = validate_synthetic_dxy_vs_yahoo(pd.Series([], dtype=float),
                                                 pd.Series([], dtype=float))
        assert not result.passed


class TestCacheExpiry:
    def test_none_is_expired(self):
        from quant.fx.data_integrity import is_cache_expired
        assert is_cache_expired(None) is True

    def test_fresh_is_not_expired(self):
        from quant.fx.data_integrity import is_cache_expired
        assert is_cache_expired(datetime.now(tz=timezone.utc), ttl_minutes=60) is False

    def test_old_is_expired(self):
        from quant.fx.data_integrity import is_cache_expired
        old = datetime(2020, 1, 1, tzinfo=timezone.utc)
        assert is_cache_expired(old, ttl_minutes=60) is True


class TestPipelineIntegrityCheck:
    def test_snapshot_check_runs(self):
        from quant.fx.data_integrity import run_pipeline_integrity_check
        snap = {"price": 104.0, "source": "yahoo",
                "as_of": datetime.now(tz=timezone.utc).isoformat(), "stale": False}
        results = run_pipeline_integrity_check(dxy_snapshot=snap)
        assert "dxy_snapshot" in results
        assert results["dxy_snapshot"].passed

    def test_empty_call_returns_empty_dict(self):
        from quant.fx.data_integrity import run_pipeline_integrity_check
        results = run_pipeline_integrity_check()
        assert results == {}
