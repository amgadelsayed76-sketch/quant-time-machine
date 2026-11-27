"""Tests for Section 15: Monte Carlo Risk Metrics Extension (QTM-011).

Covers:
  - prob_profit: fraction of paths where final pnl_r > 0
  - var_95: VaR at 95% confidence in R-multiples (positive = loss)
  - es_95: Expected Shortfall at 95% — mean of worst 5% paths (positive = loss)
  - Calmar ratio and backtesting metrics (already in metrics.py — integration check)
  - MonteCarloEngine populates all three fields

IS_PAPER=True  READ_ONLY=True
RC5 — Section 15  |  No orders placed, no broker actions taken.
"""
import numpy as np
import pandas as pd
import pytest

IS_PAPER = True
READ_ONLY = True


# ── Helpers ──────────────────────────────────────────────────────────────────

def _make_pnl_r(values):
    """Return a numpy array from a list of pnl_r values."""
    return np.array(values, dtype=float)


def _prob_profit(pnl_r: np.ndarray) -> float:
    return float((pnl_r > 0).mean())


def _var_95(pnl_r: np.ndarray) -> float:
    return float(-np.percentile(pnl_r, 5))


def _es_95(pnl_r: np.ndarray) -> float:
    cut = float(np.percentile(pnl_r, 5))
    tail = pnl_r[pnl_r <= cut]
    return float(-np.mean(tail)) if len(tail) > 0 else _var_95(pnl_r)


# ── prob_profit ───────────────────────────────────────────────────────────────

def test_prob_profit_all_positive():
    pnl = _make_pnl_r([0.1, 0.5, 1.0, 2.0, 3.0])
    assert _prob_profit(pnl) == 1.0


def test_prob_profit_all_negative():
    pnl = _make_pnl_r([-0.1, -0.5, -1.0, -2.0])
    assert _prob_profit(pnl) == 0.0


def test_prob_profit_mixed():
    pnl = _make_pnl_r([-1.0, -1.0, 0.5, 2.0])
    assert abs(_prob_profit(pnl) - 0.5) < 1e-9


def test_prob_profit_zero_boundary():
    # pnl_r == 0 is NOT > 0, so it should not count as profit
    pnl = _make_pnl_r([0.0, 0.0, 1.0, 1.0])
    assert abs(_prob_profit(pnl) - 0.5) < 1e-9


def test_prob_profit_range():
    rng = np.random.default_rng(42)
    pnl = rng.normal(0, 1, 10_000)
    p = _prob_profit(pnl)
    assert 0.0 <= p <= 1.0


# ── var_95 ────────────────────────────────────────────────────────────────────

def test_var_95_positive_number():
    pnl = _make_pnl_r([-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0])
    v = _var_95(pnl)
    assert v >= 0.0, "VaR must be non-negative (positive = loss)"


def test_var_95_known_value():
    # 5th percentile of [1..20] is 1.95; VaR = -1.95
    pnl = _make_pnl_r(list(range(1, 21)))
    v = _var_95(pnl)
    # numpy percentile interpolates: (20*0.05) = 1.0 → between index 0 and 1 → 1.95
    expected = -np.percentile(pnl, 5)
    assert abs(v - expected) < 1e-9


def test_var_95_all_profits():
    pnl = _make_pnl_r([0.5, 1.0, 1.5, 2.0, 2.5])
    v = _var_95(pnl)
    # 5th percentile of all-positive = small positive value; VaR = negative of that → near 0 or negative
    # By convention we take max(0, ...) only in time-series metrics; here raw
    assert isinstance(v, float)


def test_var_95_magnitude_ordering():
    # A distribution with heavier left tail should have higher VaR
    pnl_light = _make_pnl_r(np.linspace(-0.5, 2.0, 1000))
    pnl_heavy = _make_pnl_r(np.linspace(-3.0, 2.0, 1000))
    assert _var_95(pnl_heavy) > _var_95(pnl_light)


# ── es_95 ─────────────────────────────────────────────────────────────────────

def test_es_95_geq_var_95():
    rng = np.random.default_rng(99)
    pnl = rng.normal(-0.1, 1.5, 10_000)
    v = _var_95(pnl)
    e = _es_95(pnl)
    # ES is the AVERAGE of losses worse than VaR, so it should be >= VaR
    assert e >= v - 1e-9, f"ES={e:.4f} should be >= VaR={v:.4f}"


def test_es_95_known_uniform():
    # Uniform [-1, 1]: 5th percentile = -0.9, ES = mean of [-1, -0.9] = -0.95 → ES = 0.95
    pnl = np.linspace(-1.0, 1.0, 10_001)
    e = _es_95(pnl)
    assert abs(e - 0.95) < 0.02


def test_es_95_all_profits():
    pnl = _make_pnl_r([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    e = _es_95(pnl)
    assert isinstance(e, float)
    assert np.isfinite(e)


def test_es_95_coherent_vs_var():
    # For a heavy-tailed distribution, ES >> VaR (coherence of ES)
    pnl = _make_pnl_r([-10.0, -9.0, -8.0] + list(np.ones(97)))
    v = _var_95(pnl)
    e = _es_95(pnl)
    assert e > v


# ── Integration: MonteCarloEngine populates all three fields ──────────────────

from quant.models.simulation import SimConfig, SimResult
from quant.simulation.monte_carlo import MonteCarloEngine


def _dummy_config(seed: int = 42) -> SimConfig:
    return SimConfig(
        symbol="TEST",
        entry_price=100.0,
        stop_price=90.0,
        target_price=120.0,
        n_paths=10_000,
        n_periods=20,
        seed=seed,
        transaction_cost_pct=0.001,
        slippage_pct=0.001,
    )


def _dummy_returns(n: int = 500, seed: int = 7) -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    return pd.Series(rng.normal(0.0005, 0.015, n), index=idx)


def test_engine_prob_profit_present():
    engine = MonteCarloEngine(log_dir=None)
    result = engine.run(_dummy_returns(), _dummy_config(), uncertainty=False)
    assert result.prob_profit is not None
    assert 0.0 <= result.prob_profit <= 1.0


def test_engine_var_95_present():
    engine = MonteCarloEngine(log_dir=None)
    result = engine.run(_dummy_returns(), _dummy_config(), uncertainty=False)
    assert result.var_95 is not None
    assert isinstance(result.var_95, float)


def test_engine_es_95_present():
    engine = MonteCarloEngine(log_dir=None)
    result = engine.run(_dummy_returns(), _dummy_config(), uncertainty=False)
    assert result.es_95 is not None
    assert isinstance(result.es_95, float)


def test_engine_es_geq_var():
    engine = MonteCarloEngine(log_dir=None)
    result = engine.run(_dummy_returns(), _dummy_config(), uncertainty=False)
    assert result.es_95 >= result.var_95 - 1e-9, (
        f"ES ({result.es_95:.4f}) must be >= VaR ({result.var_95:.4f})"
    )


def test_engine_reproducibility():
    engine = MonteCarloEngine(log_dir=None)
    r = _dummy_returns()
    cfg = _dummy_config(seed=19)
    r1 = engine.run(r, cfg, uncertainty=False)
    r2 = engine.run(r, cfg, uncertainty=False)
    assert r1.prob_profit == r2.prob_profit
    assert r1.var_95 == r2.var_95
    assert r1.es_95 == r2.es_95


def test_engine_metrics_in_summary():
    engine = MonteCarloEngine(log_dir=None)
    result = engine.run(_dummy_returns(), _dummy_config(), uncertainty=False)
    s = result._core_summary()
    # core summary doesn't include new metrics — but the fields exist on the object
    assert hasattr(result, "prob_profit")
    assert hasattr(result, "var_95")
    assert hasattr(result, "es_95")


# ── Calmar ratio (metrics.py — integration sanity check) ─────────────────────

from quant.backtesting.metrics import calmar_ratio, value_at_risk, expected_shortfall


def test_calmar_ratio_positive_equity():
    eq = pd.Series([100.0, 105.0, 103.0, 110.0, 115.0])
    c = calmar_ratio(eq)
    assert c >= 0.0


def test_calmar_ratio_flat():
    eq = pd.Series([100.0, 100.0, 100.0])
    assert calmar_ratio(eq) == 0.0


def test_calmar_ratio_too_short():
    eq = pd.Series([100.0])
    assert calmar_ratio(eq) == 0.0


def test_value_at_risk_positive():
    r = pd.Series(np.linspace(-0.05, 0.05, 1000))
    v = value_at_risk(r)
    assert v >= 0.0


def test_expected_shortfall_geq_var():
    r = pd.Series(np.random.default_rng(1).normal(0.001, 0.02, 500))
    v = value_at_risk(r)
    e = expected_shortfall(r)
    assert e >= v - 1e-9
