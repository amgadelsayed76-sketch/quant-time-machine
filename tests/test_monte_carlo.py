"""Phase 5 tests — Monte Carlo, block bootstrap and regime simulation."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from quant.models.simulation import SimConfig
from quant.simulation.bootstrap import block_bootstrap, block_bootstrap_returns
from quant.simulation.monte_carlo import MonteCarloEngine, simulate, summary
from quant.simulation.regime import (
    REGIMES, classify_regimes, regime_bootstrap_returns, regime_transition_matrix,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _returns(n=500, mean=0.0005, std=0.01, seed=42) -> pd.Series:
    return pd.Series(np.random.default_rng(seed).normal(mean, std, n))


def _symmetric_returns(std=0.005, seed=7) -> pd.Series:
    """Exactly zero-mean sample, so a resampled price path is a martingale."""
    x = np.random.default_rng(seed).normal(0, std, 500)
    return pd.Series(np.concatenate([x, -x]))


def _ar1(n=2000, phi=0.6, seed=3) -> np.ndarray:
    eps = np.random.default_rng(seed).normal(0, 0.01, n)
    out = np.zeros(n)
    for i in range(1, n):
        out[i] = phi * out[i - 1] + eps[i]
    return out


def _bull_then_bear(seed=11) -> pd.Series:
    rng = np.random.default_rng(seed)
    ret = np.concatenate([rng.normal(0.003, 0.01, 300), rng.normal(-0.003, 0.01, 300)])
    return pd.Series(100 * np.cumprod(1 + ret),
                     index=pd.date_range("2020-01-01", periods=600, freq="B"))


def _config(**kwargs) -> SimConfig:
    defaults = dict(symbol="TEST", entry_price=100.0, stop_price=95.0,
                    target_price=110.0, n_periods=40, seed=123)
    defaults.update(kwargs)
    return SimConfig(**defaults)


def _mean_lag1_autocorr(paths: np.ndarray) -> float:
    a = paths[:, :-1] - paths[:, :-1].mean(axis=1, keepdims=True)
    b = paths[:, 1:] - paths[:, 1:].mean(axis=1, keepdims=True)
    return float(((a * b).sum(axis=1) / np.sqrt((a**2).sum(axis=1) * (b**2).sum(axis=1))).mean())


# ── Trade-sequence Monte Carlo ────────────────────────────────────────────────

class TestTradeSequence:
    def test_shape_and_min_paths(self):
        ret = _returns(50)
        curves = simulate(ret, n_trades=50, n_paths=10, seed=0)
        assert curves.shape == (51, 10_000)

    def test_starts_at_capital(self):
        curves = simulate(_returns(50), n_trades=10, initial_capital=5000.0, seed=0)
        assert (curves.iloc[0] == 5000.0).all()

    def test_summary_percentiles_ordered(self):
        s = summary(simulate(_returns(50), n_trades=50, seed=0), percentiles=[5, 50, 95])
        assert list(s.columns) == ["p5", "p50", "p95"]
        assert (s["p5"] <= s["p50"]).all() and (s["p50"] <= s["p95"]).all()

    def test_nan_returns_rejected(self):
        with pytest.raises(ValueError, match="NaN"):
            simulate(pd.Series([0.01, np.nan, 0.02]), n_trades=5)


# ── Block bootstrap ───────────────────────────────────────────────────────────

class TestBlockBootstrap:
    @pytest.mark.parametrize("method", ["circular", "stationary"])
    def test_shape_and_values_from_sample(self, method):
        ret = _returns()
        paths = block_bootstrap_returns(ret, 200, 75, block_size=20, seed=1, method=method)
        assert paths.shape == (200, 75)
        assert np.isin(paths, ret.to_numpy()).all()

    def test_seed_reproducible(self):
        ret = _returns()
        a = block_bootstrap_returns(ret, 100, 50, seed=5)
        b = block_bootstrap_returns(ret, 100, 50, seed=5)
        c = block_bootstrap_returns(ret, 100, 50, seed=6)
        assert np.array_equal(a, b)
        assert not np.array_equal(a, c)

    def test_blocks_are_contiguous(self):
        sample = np.arange(500, dtype=float)
        paths = block_bootstrap_returns(sample, 300, 100, block_size=20, seed=2)
        steps = np.diff(paths, axis=1) % 500
        within_block = np.ones(99, dtype=bool)
        within_block[19::20] = False
        assert (steps[:, within_block] == 1).all()

    def test_stationary_mean_block_length(self):
        sample = np.arange(5000, dtype=float)
        paths = block_bootstrap_returns(
            sample, 400, 400, block_size=20, seed=4, method="stationary")
        break_rate = ((np.diff(paths, axis=1) % 5000) != 1).mean()
        assert break_rate == pytest.approx(1 / 20, rel=0.15)

    def test_preserves_autocorrelation(self):
        series = _ar1()
        blocked = block_bootstrap_returns(series, 500, 200, block_size=20, seed=1)
        shuffled = block_bootstrap_returns(series, 500, 200, block_size=1, seed=1)
        assert _mean_lag1_autocorr(blocked) > 0.45
        assert abs(_mean_lag1_autocorr(shuffled)) < 0.05

    def test_preserves_volatility(self):
        ret = _returns(1000)
        paths = block_bootstrap_returns(ret, 2000, 250, block_size=20, seed=1)
        assert paths.std() == pytest.approx(ret.std(), rel=0.03)

    def test_equity_curves(self):
        curves = block_bootstrap(_returns(), n_paths=10, n_periods=30, seed=0)
        assert curves.shape == (31, 10_000)
        assert (curves.iloc[0] == 10_000.0).all()

    def test_invalid_inputs(self):
        ret = _returns(100)
        with pytest.raises(ValueError, match="exceeds sample size"):
            block_bootstrap_returns(ret, 10, 10, block_size=101)
        with pytest.raises(ValueError, match="unknown bootstrap method"):
            block_bootstrap_returns(ret, 10, 10, method="nope")
        with pytest.raises(ValueError, match="at least 30"):
            block_bootstrap_returns(ret.iloc[:10], 10, 10, block_size=5)


# ── Regimes ───────────────────────────────────────────────────────────────────

class TestRegimes:
    def test_classification(self):
        close = _bull_then_bear()
        regimes = classify_regimes(close)
        assert regimes.iloc[:50].isna().all()
        assert set(regimes.dropna().unique()) <= set(REGIMES)
        assert (regimes.iloc[100:300] == "bull").mean() > 0.7
        assert (regimes.iloc[400:] == "bear").mean() > 0.7

    def test_classification_is_causal(self):
        close = _bull_then_bear()
        full = classify_regimes(close)
        for k in range(60, 600, 37):
            assert classify_regimes(close.iloc[:k]).iloc[-1] == full.iloc[k - 1]

    def test_transition_matrix(self):
        matrix = regime_transition_matrix(classify_regimes(_bull_then_bear()))
        assert list(matrix.index) == list(REGIMES) == list(matrix.columns)
        assert np.allclose(matrix.sum(axis=1), 1.0)
        assert matrix.loc["bull", "bull"] > 0.8

    def test_fixed_regime_samples_only_that_regime(self):
        close = _bull_then_bear()
        ret = close.pct_change().dropna()
        regimes = classify_regimes(close).loc[ret.index]
        for name in ("bull", "bear"):
            pool = ret[regimes == name].to_numpy()
            paths = regime_bootstrap_returns(ret, regimes, 300, 40, 10, name, seed=1)
            assert paths.shape == (300, 40)
            assert np.isin(paths, pool).all()

    def test_regime_means_differ(self):
        close = _bull_then_bear()
        ret = close.pct_change().dropna()
        regimes = classify_regimes(close).loc[ret.index]
        bull = regime_bootstrap_returns(ret, regimes, 500, 40, 10, "bull", seed=1)
        bear = regime_bootstrap_returns(ret, regimes, 500, 40, 10, "bear", seed=1)
        assert bull.mean() > 0.001 and bear.mean() < -0.001

    def test_markov_mode_starts_in_latest_regime(self):
        close = _bull_then_bear()
        ret = close.pct_change().dropna()
        regimes = classify_regimes(close).loc[ret.index]
        latest = regimes.dropna().iloc[-1]
        paths = regime_bootstrap_returns(ret, regimes, 500, 40, 10, None, seed=1)
        assert np.isin(paths[:, 0], ret[regimes == latest].to_numpy()).all()
        assert np.isin(paths, ret.to_numpy()).all()

    def test_thin_regime_rejected(self):
        ret = _returns(105)
        labels = np.array(["bull"] * 100 + ["bear"] * 5, dtype=object)
        with pytest.raises(ValueError, match="only 5 historical bars"):
            regime_bootstrap_returns(ret, labels, 10, 10, 5, "bear")
        with pytest.raises(ValueError, match="only 0 historical bars"):
            regime_bootstrap_returns(ret, labels, 10, 10, 5, "sideways")


# ── Monte Carlo engine ────────────────────────────────────────────────────────

class TestMonteCarloEngine:
    def test_result_is_consistent(self):
        result = MonteCarloEngine().run(_returns(), _config(n_paths=100))
        assert result.n_paths_run == 10_000
        total = result.prob_target_first + result.prob_stop_first + result.prob_neither
        assert total == pytest.approx(1.0)
        assert result.ci_p5 <= result.ci_p25 <= result.ci_p50 <= result.ci_p75 <= result.ci_p95
        assert 0 <= result.p5_max_drawdown <= result.median_max_drawdown <= result.p95_max_drawdown <= 1
        assert len(result.equity_p50) == 41
        assert result.equity_p5[0] == result.equity_p50[0] == result.equity_p95[0] == 1.0
        assert all(a <= b <= c for a, b, c in
                   zip(result.equity_p5, result.equity_p50, result.equity_p95))

    def test_seed_reproducible(self):
        engine = MonteCarloEngine()
        a = engine.run(_returns(), _config(seed=9))
        b = engine.run(_returns(), _config(seed=9))
        c = engine.run(_returns(), _config(seed=10))
        assert a.expected_r == b.expected_r and a.equity_p5 == b.equity_p5
        assert a.expected_r != c.expected_r

    def test_random_seed_is_recorded_and_replayable(self):
        engine = MonteCarloEngine()
        first = engine.run(_returns(), _config(seed=None))
        assert first.seed_used is not None
        replay = engine.run(_returns(), _config(seed=first.seed_used))
        assert replay.expected_r == first.expected_r
        assert replay.prob_target_first == first.prob_target_first

    def test_driftless_walk_matches_theory(self):
        """Zero drift, target 2R away: P(target first) ~ 1/3 and expected R ~ 0."""
        config = _config(stop_price=98.0, target_price=104.0, n_periods=400,
                         block_size=1, transaction_cost_pct=0.0, slippage_pct=0.0, frictionless=True)
        result = MonteCarloEngine().run(_symmetric_returns(), config)
        assert result.prob_neither < 0.01
        assert result.prob_target_first == pytest.approx(1 / 3, abs=0.04)
        assert -0.10 < result.expected_r < 0.03

    def test_costs_reduce_expected_r_by_known_amount(self):
        engine = MonteCarloEngine()
        ret = _returns()
        free = engine.run(ret, _config(transaction_cost_pct=0.0, slippage_pct=0.0, frictionless=True))
        costly = engine.run(ret, _config(transaction_cost_pct=0.001, slippage_pct=0.001))
        # Round trip of 0.2% per side on ~$100 against $5 risk is about 0.08R
        assert free.expected_r - costly.expected_r == pytest.approx(0.08, abs=0.01)
        assert free.prob_target_first == costly.prob_target_first

    def test_drift_moves_probabilities(self):
        engine = MonteCarloEngine()
        up = engine.run(_returns(mean=0.004), _config())
        down = engine.run(_returns(mean=-0.004), _config())
        assert up.prob_target_first > 0.6 > 0.2 > down.prob_target_first
        assert up.expected_r > 0 > down.expected_r

    def test_short_trade(self):
        config = _config(stop_price=105.0, target_price=90.0)
        result = MonteCarloEngine().run(_returns(mean=-0.004), config)
        assert result.prob_target_first > 0.6
        assert result.expected_r > 0

    def test_r_multiple_bounds_for_long(self):
        config = _config(transaction_cost_pct=0.0, slippage_pct=0.0, frictionless=True)
        result = MonteCarloEngine().run(_returns(), config)
        assert result.ci_p95 <= config.reward_risk + 1e-9

    def test_parametric_method(self):
        result = MonteCarloEngine().run(_returns(mean=0.004), _config(method="parametric"))
        assert result.prob_target_first > 0.6

    def test_regime_conditioning(self):
        engine = MonteCarloEngine()
        close = _bull_then_bear()
        bull = engine.run_from_prices(close, _config(method="regime", regime="bull"))
        bear = engine.run_from_prices(close, _config(method="regime", regime="bear"))
        assert bull.prob_target_first > bear.prob_target_first + 0.3
        assert bull.expected_r > 0 > bear.expected_r

    def test_regime_markov_mode_runs(self):
        result = MonteCarloEngine().run_from_prices(
            _bull_then_bear(), _config(method="regime"))
        total = result.prob_target_first + result.prob_stop_first + result.prob_neither
        assert total == pytest.approx(1.0)
        # History ends in a bear regime, so a long trade should be unfavourable
        assert result.prob_stop_first > result.prob_target_first

    def test_regime_method_without_labels_derives_them(self):
        ret = _bull_then_bear().pct_change().dropna()
        result = MonteCarloEngine().run(ret, _config(method="regime", regime="bull"))
        assert result.prob_target_first > 0.5

    @pytest.mark.parametrize("kwargs", [
        dict(stop_price=105.0),                    # stop and target both above entry
        dict(stop_price=100.0),                    # zero risk
        dict(target_price=100.0),
        dict(stop_price=-1.0),
    ])
    def test_invalid_levels_rejected(self, kwargs):
        with pytest.raises(ValueError):
            MonteCarloEngine().run(_returns(), _config(**kwargs))

    def test_bad_inputs_rejected(self):
        engine = MonteCarloEngine()
        with pytest.raises(ValueError, match="at least 30"):
            engine.run(_returns(10), _config(block_size=5))
        with pytest.raises(ValueError, match="NaN"):
            engine.run(pd.Series([np.nan] * 50), _config())
        with pytest.raises(ValueError, match="unknown method"):
            engine.run(_returns(), _config(method="magic"))

    def test_save_writes_reproducible_record(self, tmp_path):
        engine = MonteCarloEngine()
        result = engine.run(_returns(), _config(seed=77))
        path = engine.save(result, tmp_path)
        record = json.loads(path.read_text(encoding="utf-8"))
        assert record["seed_used"] == 77
        assert record["config"]["block_size"] == 20
        assert record["n_paths_run"] == 10_000
        assert record["expected_r"] == result.expected_r
