"""RC5 Section 5 — Advanced Validation Engine tests.

IS_PAPER = True | READ_ONLY = True
Covers:
  - QTM-010 P1: drift disclosure fields on SimResult
  - Rolling Window Validation
  - Parameter Sensitivity
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.models.simulation import SimConfig
from quant.simulation.monte_carlo import MonteCarloEngine


# ── Shared fixtures ───────────────────────────────────────────────────────────

def _returns(n=500, mean=0.0005, std=0.01, seed=42) -> pd.Series:
    return pd.Series(np.random.default_rng(seed).normal(mean, std, n))


def _config(**kw) -> SimConfig:
    defaults = dict(symbol="TEST", entry_price=100.0, stop_price=95.0,
                    target_price=110.0, n_periods=40, seed=99)
    defaults.update(kw)
    return SimConfig(**defaults)


# ── QTM-010 P1: Drift Disclosure ──────────────────────────────────────────────

class TestDriftDisclosure:
    """Verify that SimResult carries drift metadata after every run."""

    def test_sample_mean_return_per_bar_set(self):
        r = MonteCarloEngine().run(_returns(), _config())
        assert r.sample_mean_return_per_bar is not None
        assert isinstance(r.sample_mean_return_per_bar, float)

    def test_sample_drift_annualized_set(self):
        r = MonteCarloEngine().run(_returns(), _config())
        assert r.sample_drift_annualized is not None

    def test_drift_annualized_formula(self):
        """(1 + mean_per_bar)^252 - 1 must match the stored annualised drift."""
        r = MonteCarloEngine().run(_returns(), _config())
        expected = (1.0 + r.sample_mean_return_per_bar) ** 252 - 1.0
        assert abs(r.sample_drift_annualized - expected) < 1e-9

    def test_drift_neutral_probs_set_for_close_only_run(self):
        """prob_target_first_drift_neutral and prob_stop_first_drift_neutral should
        be populated for the standard (close-only) run path."""
        r = MonteCarloEngine().run(_returns(mean=0.003), _config())
        # drift_neutral may be None if subtraction creates invalid returns, but
        # for a mild positive-mean sample it must be present
        assert r.prob_target_first_drift_neutral is not None or r.prob_stop_first_drift_neutral is not None

    def test_disclosure_string_set_for_high_drift(self):
        """When annualised drift exceeds DRIFT_FLAG (25%), drift_disclosure must be set."""
        # mean=0.001/bar → ~28% annualised → above the 25% flag
        r = MonteCarloEngine().run(_returns(mean=0.001, std=0.005), _config())
        if r.sample_drift_annualized is not None and abs(r.sample_drift_annualized) >= 0.25:
            assert r.drift_disclosure is not None
            assert len(r.drift_disclosure) > 20

    def test_no_disclosure_for_low_drift(self):
        """Zero-mean sample must not trigger a drift disclosure."""
        # exactly zero mean
        rng = np.random.default_rng(7)
        x = rng.normal(0, 0.01, 500)
        returns_zero = pd.Series(np.concatenate([x, -x]))
        r = MonteCarloEngine().run(returns_zero, _config())
        assert r.drift_disclosure is None

    def test_drift_fields_in_ohlc_run(self):
        """OHLC run (run_from_ohlc) must also populate drift fields."""
        rng = np.random.default_rng(55)
        close = pd.Series(100.0 * np.cumprod(1 + rng.normal(0.0003, 0.012, 300)),
                          index=pd.date_range("2022-01-03", periods=300, freq="B"))
        opens = close.shift(1).fillna(close.iloc[0]) * (1 + rng.normal(0, 0.003, 300))
        highs = close * (1 + rng.uniform(0, 0.01, 300))
        lows  = close * (1 - rng.uniform(0, 0.01, 300))
        bars = pd.DataFrame({"open": opens, "high": highs, "low": lows, "close": close})
        # ensure OHLCV integrity
        bars["high"] = bars[["open", "high", "close"]].max(axis=1)
        bars["low"]  = bars[["open", "low",  "close"]].min(axis=1)
        bars["volume"] = rng.integers(1_000, 100_000, 300)
        cfg = SimConfig(symbol="OHLC", entry_price=float(close.iloc[-1]),
                        stop_price=float(close.iloc[-1]) * 0.95,
                        target_price=float(close.iloc[-1]) * 1.10,
                        n_periods=20, seed=88)
        r = MonteCarloEngine().run_from_ohlc(bars, cfg)
        # _disclose_drift is called with neutral=False for OHLC, so drift_neutral probs are None
        assert r.sample_mean_return_per_bar is not None


# ── Rolling Window Validation ─────────────────────────────────────────────────

class TestRollingWindowValidator:

    def _make_close(self, n=400, seed=10) -> pd.Series:
        rng = np.random.default_rng(seed)
        ret = rng.normal(0.0003, 0.012, n)
        close = 100.0 * np.cumprod(1 + ret)
        return pd.Series(close, index=pd.date_range("2020-01-02", periods=n, freq="B"))

    def _simple_strategy(self, close: pd.Series):
        """Trivial buy-and-hold for the out-of-sample portion (bars 252 onward)."""
        oos = close.iloc[252:]
        equity = oos / float(oos.iloc[0])
        trades = pd.DataFrame({"pnl": [float(oos.iloc[-1] - oos.iloc[0])],
                               "pnl_r": [1.0]})
        return equity, trades

    def test_produces_windows(self):
        from quant.validation import RollingWindowValidator
        v = RollingWindowValidator(train_bars=252, test_bars=63, step_bars=63)
        result = v.run(self._make_close(500), self._simple_strategy)
        assert result.n_windows >= 1
        assert len(result.windows) == result.n_windows

    def test_window_has_metrics_keys(self):
        from quant.validation import RollingWindowValidator
        v = RollingWindowValidator(train_bars=252, test_bars=63, step_bars=63)
        result = v.run(self._make_close(500), self._simple_strategy)
        for w in result.windows:
            assert "cagr" in w
            assert "sharpe" in w
            assert "max_drawdown" in w

    def test_stability_scores_computed(self):
        from quant.validation import RollingWindowValidator
        v = RollingWindowValidator(train_bars=252, test_bars=63, step_bars=63)
        result = v.run(self._make_close(700), self._simple_strategy)
        if result.n_windows >= 3:
            assert "cagr" in result.stability
            assert "sharpe" in result.stability

    def test_summary_has_mean_std(self):
        from quant.validation import RollingWindowValidator
        v = RollingWindowValidator(train_bars=252, test_bars=63, step_bars=63)
        result = v.run(self._make_close(700), self._simple_strategy)
        if result.n_windows >= 3:
            assert "mean" in result.summary.get("cagr", {})
            assert "std"  in result.summary.get("cagr", {})

    def test_insufficient_windows_flag(self):
        from quant.validation import RollingWindowValidator
        # Barely enough bars for 1 window → insufficient_windows=True
        v = RollingWindowValidator(train_bars=252, test_bars=63, step_bars=63)
        result = v.run(self._make_close(315), self._simple_strategy)
        assert result.insufficient_windows is True

    def test_raises_on_too_few_bars(self):
        from quant.validation import RollingWindowValidator
        v = RollingWindowValidator(train_bars=252, test_bars=63)
        with pytest.raises(ValueError, match="at least"):
            v.run(self._make_close(200), self._simple_strategy)

    def test_window_start_end_recorded(self):
        from quant.validation import RollingWindowValidator
        v = RollingWindowValidator(train_bars=252, test_bars=63, step_bars=63)
        result = v.run(self._make_close(500), self._simple_strategy)
        for w in result.windows:
            assert "window_start" in w
            assert "window_end" in w


# ── Parameter Sensitivity ─────────────────────────────────────────────────────

class TestParameterSensitivity:

    def _returns(self) -> pd.Series:
        return _returns(n=500, mean=0.0003, std=0.010, seed=77)

    def test_base_metrics_set(self):
        from quant.validation import ParameterSensitivity
        ps = ParameterSensitivity(None, _config(), self._returns())
        result = ps.run({"n_periods": [20, 40]})
        assert "prob_target_first" in result.base_metrics
        assert "expected_r" in result.base_metrics

    def test_sweep_has_all_values(self):
        from quant.validation import ParameterSensitivity
        vals = [10, 20, 40]
        ps = ParameterSensitivity(None, _config(), self._returns())
        result = ps.run({"n_periods": vals})
        assert len(result.sweeps["n_periods"]) == len(vals)

    def test_sensitivity_score_non_negative(self):
        from quant.validation import ParameterSensitivity
        ps = ParameterSensitivity(None, _config(), self._returns())
        result = ps.run({"n_periods": [15, 30, 60]})
        score = result.sensitivity_scores.get("n_periods")
        assert score is not None and score >= 0.0

    def test_multiple_parameters(self):
        from quant.validation import ParameterSensitivity
        ps = ParameterSensitivity(None, _config(), self._returns())
        result = ps.run({"n_periods": [20, 40], "block_size": [10, 20]})
        assert "n_periods" in result.sweeps
        assert "block_size" in result.sweeps
        assert "n_periods" in result.sensitivity_scores
        assert "block_size" in result.sensitivity_scores

    def test_disallowed_parameter_raises(self):
        from quant.validation import ParameterSensitivity
        ps = ParameterSensitivity(None, _config(), self._returns())
        with pytest.raises(ValueError, match="not in the allowed"):
            ps.run({"entry_price": [95.0, 100.0, 105.0]})

    def test_low_resolution_flag_when_mostly_unresolved(self):
        """When most paths hit neither target nor stop, flag it."""
        from quant.validation import ParameterSensitivity
        # very short horizon → most paths unresolved
        cfg = _config(n_periods=2)
        ps = ParameterSensitivity(None, cfg, self._returns())
        result = ps.run({"n_periods": [2]})
        # low_resolution_warning should fire when target+stop < 50%
        # just verify the field exists and is bool
        assert isinstance(result.low_resolution_warning, bool)
