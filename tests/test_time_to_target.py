"""Test suite for QTM v1.1.0 — Time-to-Target Engine.

IS_PAPER=True | EXECUTION_BLOCKED=True | READ_ONLY=True
No real trading under any circumstances.

Covers:
  - Probability correctness (sum to 1 for each horizon)
  - Monotonicity in horizon and target
  - Multi-target independence
  - FPT statistics
  - Wilson CI coverage
  - Reproducibility (same seed → same result)
  - History uncertainty band
  - Three models (bootstrap, gbm, regime)
  - Edge cases
  - Performance (10k paths in reasonable time)
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from quant.models.time_to_target import (
    DEFAULT_HORIZONS, DEFAULT_TARGET_PCTS, SUPPORTED_MODELS, FPTStats,
    HorizonResult, TTTConfig, TTTResult,
)
from quant.simulation.time_to_target import (
    OUTER_RESAMPLES, TimeToTargetEngine, _wilson_interval,
)

IS_PAPER = True
EXECUTION_BLOCKED = True
READ_ONLY = True

# ── Helpers ────────────────────────────────────────────────────────────────────

def _make_config(**kw) -> TTTConfig:
    base = dict(
        symbol="TEST",
        entry_price=100.0,
        stop_price=90.0,
        target_pcts=[0.10, 0.20],
        horizons=[21, 63],
        n_paths=10_000,
        model="bootstrap",
        seed=42,
    )
    base.update(kw)
    return TTTConfig(**base)


def _synth_returns(n: int = 500, seed: int = 7) -> pd.Series:
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0005, 0.015, size=n)
    return pd.Series(r)


def _synth_close(n: int = 500, seed: int = 7, start: float = 100.0) -> pd.Series:
    r = _synth_returns(n, seed)
    close = start * (1 + r).cumprod()
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    return pd.Series(close.values, index=idx)


# ── Safety guards ──────────────────────────────────────────────────────────────

def test_safety_flags():
    assert IS_PAPER is True
    assert EXECUTION_BLOCKED is True
    assert READ_ONLY is True


# ── TTTConfig validation ───────────────────────────────────────────────────────

def test_tttconfig_defaults():
    cfg = TTTConfig(symbol="AAPL", entry_price=150.0, stop_price=130.0)
    assert cfg.target_pcts == sorted(DEFAULT_TARGET_PCTS)
    assert cfg.horizons == sorted(DEFAULT_HORIZONS)
    assert cfg.n_paths == 10_000
    assert cfg.model == "bootstrap"


def test_tttconfig_min_paths_enforced():
    cfg = TTTConfig(symbol="X", entry_price=10.0, stop_price=9.0, n_paths=100)
    assert cfg.n_paths == 10_000   # enforced minimum


def test_tttconfig_stop_must_be_below_entry():
    with pytest.raises(ValueError, match="stop_price"):
        TTTConfig(symbol="X", entry_price=10.0, stop_price=11.0)


def test_tttconfig_target_pcts_sorted_deduped():
    cfg = TTTConfig(
        symbol="X", entry_price=10.0, stop_price=9.0,
        target_pcts=[0.30, 0.10, 0.10, 0.20]
    )
    assert cfg.target_pcts == [0.10, 0.20, 0.30]


def test_tttconfig_invalid_model():
    with pytest.raises(ValueError, match="model"):
        TTTConfig(symbol="X", entry_price=10.0, stop_price=9.0, model="unknown")


def test_tttconfig_target_prices():
    cfg = _make_config(entry_price=100.0, target_pcts=[0.10, 0.20])
    expected = [100.0 * 1.10, 100.0 * 1.20]
    assert all(abs(a - b) < 1e-9 for a, b in zip(cfg.target_prices, expected))


def test_tttconfig_cost_rate():
    cfg = _make_config(transaction_cost_pct=0.001, slippage_pct=0.001)
    assert abs(cfg.cost_rate - 0.002) < 1e-10


# ── Wilson interval ────────────────────────────────────────────────────────────

def test_wilson_interval_valid():
    lo, hi = _wilson_interval(5000, 10000)
    assert 0.0 <= lo < hi <= 1.0
    assert abs((lo + hi) / 2 - 0.5) < 0.02


def test_wilson_interval_zero():
    lo, hi = _wilson_interval(0, 0)
    assert lo == 0.0 and hi == 1.0


def test_wilson_interval_all():
    lo, hi = _wilson_interval(10000, 10000)
    assert lo > 0.9


# ── Engine — bootstrap model ───────────────────────────────────────────────────

@pytest.fixture(scope="module")
def engine():
    return TimeToTargetEngine(log_dir=None)


@pytest.fixture(scope="module")
def result_bootstrap(engine):
    cfg = _make_config(model="bootstrap", seed=42, n_paths=10_000)
    close = _synth_close()
    return engine.run_from_prices(close, cfg, uncertainty=False)


def test_probabilities_sum_to_one(result_bootstrap):
    r = result_bootstrap
    for ti in range(r.n_targets):
        for hi in range(r.n_horizons):
            total = (r.prob_target[ti][hi]
                     + r.prob_stop[ti][hi]
                     + r.prob_neither[ti][hi])
            assert abs(total - 1.0) < 1e-6, f"sum={total} at target={ti},horizon={hi}"


def test_prob_target_monotone_in_horizon(result_bootstrap):
    """Higher horizon → higher or equal P(reach target first)."""
    r = result_bootstrap
    for ti in range(r.n_targets):
        probs = [r.prob_target[ti][hi] for hi in range(r.n_horizons)]
        for a, b in zip(probs, probs[1:]):
            assert a <= b + 1e-4, f"non-monotone target probs: {probs}"


def test_prob_stop_monotone_in_horizon(result_bootstrap):
    """Higher horizon → higher or equal P(stop first)."""
    r = result_bootstrap
    for ti in range(r.n_targets):
        probs = [r.prob_stop[ti][hi] for hi in range(r.n_horizons)]
        for a, b in zip(probs, probs[1:]):
            assert a <= b + 1e-4, f"non-monotone stop probs: {probs}"


def test_prob_target_decreases_with_higher_target(result_bootstrap):
    """Higher target percentage → lower or equal P(reach target first)."""
    r = result_bootstrap
    for hi in range(r.n_horizons):
        probs = [r.prob_target[ti][hi] for ti in range(r.n_targets)]
        for a, b in zip(probs, probs[1:]):
            assert a >= b - 1e-4, f"non-monotone probs across targets: {probs}"


def test_wilson_ci_covers_point_estimate(result_bootstrap):
    r = result_bootstrap
    for ti in range(r.n_targets):
        for hi in range(r.n_horizons):
            pt = r.prob_target[ti][hi]
            lo, hi_ = r.prob_target_ci95[ti][hi]
            assert lo <= pt + 1e-6
            assert hi_ >= pt - 1e-6


def test_fpt_stats_count(result_bootstrap):
    r = result_bootstrap
    assert len(r.fpt_stats) == r.n_targets
    for fs in r.fpt_stats:
        assert isinstance(fs, FPTStats)
        assert 0.0 <= fs.hit_rate_unconditional <= 1.0


def test_fpt_monotone_in_target(result_bootstrap):
    """Lower target → hit faster on average (smaller median FPT or None)."""
    r = result_bootstrap
    medians = [fs.fpt_median for fs in r.fpt_stats]
    for a, b in zip(medians, medians[1:]):
        if a is not None and b is not None:
            assert a <= b + 5, f"FPT median not monotone: {medians}"


def test_bars_used_positive(result_bootstrap):
    assert result_bootstrap.bars_used > 0


def test_seed_recorded(result_bootstrap):
    assert result_bootstrap.seed_used == 42


# ── Reproducibility ────────────────────────────────────────────────────────────

def test_same_seed_same_result(engine):
    cfg = _make_config(seed=99, model="gbm", n_paths=10_000)
    close = _synth_close()
    r1 = engine.run_from_prices(close, cfg, uncertainty=False)
    r2 = engine.run_from_prices(close, cfg, uncertainty=False)
    assert r1.prob_target == r2.prob_target
    assert r1.prob_stop == r2.prob_stop


def test_different_seeds_differ(engine):
    close = _synth_close()
    r1 = engine.run_from_prices(close, _make_config(seed=1, model="gbm"), uncertainty=False)
    r2 = engine.run_from_prices(close, _make_config(seed=2, model="gbm"), uncertainty=False)
    # At least one cell differs (with overwhelming probability)
    flat1 = [v for row in r1.prob_target for v in row]
    flat2 = [v for row in r2.prob_target for v in row]
    assert flat1 != flat2


# ── All three models ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("model", list(SUPPORTED_MODELS))
def test_model_runs_and_probs_valid(engine, model):
    cfg = _make_config(model=model, seed=0, n_paths=10_000)
    close = _synth_close()
    r = engine.run_from_prices(close, cfg, uncertainty=False)
    for ti in range(r.n_targets):
        for hi in range(r.n_horizons):
            total = (r.prob_target[ti][hi]
                     + r.prob_stop[ti][hi]
                     + r.prob_neither[ti][hi])
            assert abs(total - 1.0) < 1e-5, f"model={model} sum={total}"


# ── get_cell convenience ───────────────────────────────────────────────────────

def test_get_cell_returns_horizon_result(result_bootstrap):
    r = result_bootstrap
    cell = r.get_cell(r.config.target_pcts[0], r.config.horizons[0])
    assert isinstance(cell, HorizonResult)
    total = cell.prob_target_first + cell.prob_stop_first + cell.prob_neither
    assert abs(total - 1.0) < 1e-6


def test_get_cell_invalid_target_raises(result_bootstrap):
    with pytest.raises(ValueError):
        result_bootstrap.get_cell(0.999, result_bootstrap.config.horizons[0])


# ── summary_matrix ─────────────────────────────────────────────────────────────

def test_summary_matrix_shape(result_bootstrap):
    m = result_bootstrap.summary_matrix()
    expected = result_bootstrap.n_targets * result_bootstrap.n_horizons
    assert len(m["cells"]) == expected
    assert m["symbol"] == "TEST"


# ── History uncertainty ─────────────────────────────────────────────────────────

def test_uncertainty_band_structure(engine):
    cfg = _make_config(seed=42, n_paths=10_000)
    close = _synth_close()
    r = engine.run_from_prices(close, cfg, uncertainty=True)
    assert r.history_uncertainty is not None
    band = r.history_uncertainty
    assert "prob_target" in band
    assert "p5" in band["prob_target"]
    assert "p50" in band["prob_target"]
    assert "p95" in band["prob_target"]
    assert band["n_resamples"] > 0


# ── Edge cases ─────────────────────────────────────────────────────────────────

def test_very_tight_stop(engine):
    """Stop very close to entry — almost all paths hit stop quickly."""
    cfg = _make_config(
        entry_price=100.0, stop_price=99.9,
        target_pcts=[0.50], horizons=[252],
        model="gbm", seed=1, n_paths=10_000,
    )
    r = engine.run_from_prices(_synth_close(), cfg, uncertainty=False)
    # With a 0.1% stop, most paths hit stop before +50% target
    assert r.prob_stop[0][0] > 0.5


def test_very_far_target(engine):
    """Target far away — high P(neither) for short horizon."""
    cfg = _make_config(
        entry_price=100.0, stop_price=90.0,
        target_pcts=[2.0],      # +200%
        horizons=[21],           # 1 month
        model="gbm", seed=2, n_paths=10_000,
    )
    r = engine.run_from_prices(_synth_close(), cfg, uncertainty=False)
    # 200% in 21 days is very unlikely
    assert r.prob_target[0][0] < 0.05


def test_short_history(engine):
    """Engine handles short history (60 bars)."""
    close = _synth_close(n=60)
    cfg = _make_config(model="bootstrap", seed=5, n_paths=10_000)
    r = engine.run_from_prices(close, cfg, uncertainty=False)
    assert r.bars_used > 0


def test_as_of_excludes_future(engine):
    """run_from_prices with as_of drops bars after the timestamp."""
    close = _synth_close(n=252)
    cutoff = close.index[125]
    cfg = _make_config(model="bootstrap", seed=6, n_paths=10_000)
    r = engine.run_from_prices(close, cfg, as_of=cutoff, uncertainty=False)
    # bars_used should be <= 126 (bars 0..125 kept, 125 returns)
    assert r.bars_dropped_after_as_of > 0


# ── Performance ────────────────────────────────────────────────────────────────

def test_10k_paths_runs_in_reasonable_time(engine):
    """10,000 paths with 2 targets and 2 horizons should finish in < 60s."""
    cfg = _make_config(model="bootstrap", seed=0, n_paths=10_000)
    close = _synth_close()
    t0 = time.time()
    engine.run_from_prices(close, cfg, uncertainty=False)
    elapsed = time.time() - t0
    assert elapsed < 60.0, f"Too slow: {elapsed:.1f}s for 10k paths"


# ── run() API ─────────────────────────────────────────────────────────────────

def test_run_from_returns_series(engine):
    r_series = _synth_returns()
    cfg = _make_config(model="bootstrap", seed=42, n_paths=10_000)
    result = engine.run(r_series, cfg, uncertainty=False)
    assert isinstance(result, TTTResult)
    for ti in range(result.n_targets):
        for hi in range(result.n_horizons):
            total = (result.prob_target[ti][hi]
                     + result.prob_stop[ti][hi]
                     + result.prob_neither[ti][hi])
            assert abs(total - 1.0) < 1e-5


# ── Drift disclosure ───────────────────────────────────────────────────────────

def test_drift_disclosure_on_extreme_drift(engine):
    """Strongly upward-biased history should trigger drift disclosure."""
    rng = np.random.default_rng(99)
    r = pd.Series(rng.normal(0.004, 0.01, size=500))   # ~165% annual drift
    cfg = _make_config(model="gbm", seed=0, n_paths=10_000)
    result = engine.run(r, cfg, uncertainty=False)
    assert result.drift_disclosure is not None


def test_no_drift_disclosure_on_normal_drift(engine):
    """Near-zero drift should NOT trigger disclosure."""
    rng = np.random.default_rng(99)
    r = pd.Series(rng.normal(0.0001, 0.01, size=500))   # ~2.5% annual drift
    cfg = _make_config(model="gbm", seed=0, n_paths=10_000)
    result = engine.run(r, cfg, uncertainty=False)
    assert result.drift_disclosure is None
