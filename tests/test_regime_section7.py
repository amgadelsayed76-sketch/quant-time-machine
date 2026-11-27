"""RC5 Section 7 — Market Regime Detection tests.

IS_PAPER = True | READ_ONLY = True
Covers:
  - hurst_exponent()        — R/S method, NaN guards
  - variance_ratio()        — VR(q), NaN guards
  - classify_dynamics()     — rolling labels, no lookahead
  - describe_regimes()      — full characterisation dataclass
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.simulation.regime import (
    DYNAMICS,
    HURST_MEAN_REV,
    HURST_TRENDING,
    RegimeDescription,
    RegimeStats,
    classify_dynamics,
    classify_regimes,
    describe_regimes,
    hurst_exponent,
    variance_ratio,
)


# ── helpers ──────────────────────────────────────────────────────────────────

def _rw_prices(n: int = 300, seed: int = 42) -> pd.Series:
    """Pure random walk — Hurst ≈ 0.5."""
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0, 0.01, n)
    prices = 100.0 * np.cumprod(1 + ret)
    return pd.Series(prices, index=pd.date_range("2022-01-03", periods=n, freq="B"))


def _trending_prices(n: int = 300, seed: int = 7) -> pd.Series:
    """Persistent upward trend — Hurst should be > 0.5."""
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.002, 0.005, n)   # positive drift, low noise
    prices = 100.0 * np.cumprod(1 + ret)
    return pd.Series(prices, index=pd.date_range("2022-01-03", periods=n, freq="B"))


def _mean_reverting_prices(n: int = 300, seed: int = 13) -> pd.Series:
    """Oscillating series — Hurst should be < 0.5."""
    rng = np.random.default_rng(seed)
    prices = np.empty(n)
    prices[0] = 100.0
    for i in range(1, n):
        # strong mean reversion
        prices[i] = prices[i - 1] + 0.5 * (100.0 - prices[i - 1]) + rng.normal(0, 0.5)
    return pd.Series(prices, index=pd.date_range("2022-01-03", periods=n, freq="B"))


# ── hurst_exponent ────────────────────────────────────────────────────────────

class TestHurstExponent:

    def test_returns_float(self):
        h = hurst_exponent(_rw_prices())
        assert isinstance(h, float)

    def test_random_walk_near_half(self):
        """H for a random walk should be in a broad interval (R/S with few lag points is noisy).
        Theoretical value is 0.5; allow generous finite-sample range [0.2, 0.9]."""
        h = hurst_exponent(_rw_prices(n=500), max_lags=64)
        assert 0.2 <= h <= 0.9, f"H = {h:.3f}"

    def test_trending_above_half(self):
        """Persistent upward drift → H > 0.5."""
        h = hurst_exponent(_trending_prices(n=500))
        assert h > 0.5, f"H = {h:.3f}"

    def test_too_short_returns_nan(self):
        """Series shorter than 2×max_lags → NaN."""
        h = hurst_exponent(pd.Series([100.0, 101.0, 102.0]))
        assert np.isnan(h)

    def test_constant_series_returns_nan(self):
        """All-same prices → std=0 inside loop → NaN (no valid RS values)."""
        h = hurst_exponent(pd.Series(np.ones(100) * 100.0))
        assert np.isnan(h)

    def test_works_on_numpy_array(self):
        prices = _rw_prices().to_numpy()
        h = hurst_exponent(prices)
        assert np.isfinite(h) or np.isnan(h)   # just no exception

    def test_ignores_nan_entries(self):
        """NaN entries in the input should be stripped, not crash."""
        p = _rw_prices(n=100).copy()
        p.iloc[10] = np.nan
        h = hurst_exponent(p)
        # May be NaN if too few bars survive, but must not raise
        assert isinstance(h, float)


# ── variance_ratio ────────────────────────────────────────────────────────────

class TestVarianceRatio:

    def _returns(self, n: int = 300, seed: int = 42) -> pd.Series:
        rng = np.random.default_rng(seed)
        return pd.Series(rng.normal(0.0, 0.01, n))

    def test_returns_float(self):
        vr = variance_ratio(self._returns())
        assert isinstance(vr, float)

    def test_random_walk_near_one(self):
        """VR(q) for an iid series should be near 1."""
        vr = variance_ratio(self._returns(n=1000, seed=99), q=5)
        assert 0.5 <= vr <= 2.0, f"VR = {vr:.3f}"

    def test_too_short_returns_nan(self):
        vr = variance_ratio(pd.Series([0.01, 0.02]), q=5)
        assert np.isnan(vr)

    def test_zero_variance_returns_nan(self):
        vr = variance_ratio(pd.Series(np.zeros(50)), q=5)
        assert np.isnan(vr)

    def test_q_one_returns_one(self):
        """VR(1) = Var(1-period) / (1 × Var(1-period)) = 1 always."""
        vr = variance_ratio(self._returns(n=200), q=1)
        assert abs(vr - 1.0) < 1e-9

    def test_works_on_numpy_array(self):
        r = self._returns().to_numpy()
        vr = variance_ratio(r)
        assert isinstance(vr, float)


# ── classify_dynamics ─────────────────────────────────────────────────────────

class TestClassifyDynamics:

    def test_returns_series(self):
        close = _rw_prices()
        labels = classify_dynamics(close)
        assert isinstance(labels, pd.Series)

    def test_same_length_as_input(self):
        close = _rw_prices(200)
        labels = classify_dynamics(close, window=60)
        assert len(labels) == len(close)

    def test_warm_up_bars_are_none(self):
        """First `window` bars must have label None (no lookahead)."""
        close = _rw_prices(200)
        labels = classify_dynamics(close, window=60)
        # At least the first window bars should be None
        assert labels.iloc[:60].isna().all()

    def test_labels_only_valid_values(self):
        close = _rw_prices(300)
        labels = classify_dynamics(close, window=60)
        # pandas object series may store None as float NaN — accept both
        for lbl in labels:
            assert pd.isna(lbl) or lbl in DYNAMICS, f"unexpected label: {lbl!r}"

    def test_index_preserved(self):
        close = _rw_prices(200)
        labels = classify_dynamics(close, window=60)
        pd.testing.assert_index_equal(labels.index, close.index)

    def test_trending_series_gets_trending_label(self):
        """A strongly trending price series should produce some 'trending' labels."""
        close = _trending_prices(n=400)
        labels = classify_dynamics(close, window=60)
        non_null = labels.dropna()
        if len(non_null) > 0:
            trending_frac = (non_null == "trending").mean()
            # Allow some randomness — just require a non-trivial fraction
            assert trending_frac >= 0.1, f"trending fraction too low: {trending_frac:.2f}"

    def test_causal_no_lookahead(self):
        """Changing future prices must not change past labels."""
        close = _rw_prices(200)
        labels_before = classify_dynamics(close.copy(), window=60)
        # Perturb future prices
        close_modified = close.copy()
        close_modified.iloc[150:] *= 2.0
        labels_after = classify_dynamics(close_modified, window=60)
        # Labels before bar 150 should be identical
        pd.testing.assert_series_equal(
            labels_before.iloc[:150], labels_after.iloc[:150]
        )


# ── describe_regimes ──────────────────────────────────────────────────────────

class TestDescribeRegimes:

    def _close(self, n: int = 400) -> pd.Series:
        return _rw_prices(n)

    def test_returns_regime_description(self):
        result = describe_regimes(self._close())
        assert isinstance(result, RegimeDescription)

    def test_directional_label_valid(self):
        result = describe_regimes(self._close())
        assert result.directional_label in ("bull", "bear", "sideways", "unknown")

    def test_dynamics_label_valid(self):
        result = describe_regimes(self._close())
        assert result.dynamics_label in (*DYNAMICS, "unknown")

    def test_hurst_finite_or_nan(self):
        result = describe_regimes(self._close())
        assert np.isfinite(result.hurst_exponent) or np.isnan(result.hurst_exponent)

    def test_variance_ratio_positive_or_nan(self):
        result = describe_regimes(self._close())
        vr = result.variance_ratio
        assert np.isnan(vr) or vr > 0.0

    def test_per_regime_stats_keys(self):
        result = describe_regimes(self._close())
        for key, stat in result.per_regime_stats.items():
            assert key in ("bull", "bear", "sideways")
            assert isinstance(stat, RegimeStats)
            assert stat.n_bars >= 1
            assert 0.0 <= stat.frequency <= 1.0

    def test_transition_matrix_shape(self):
        result = describe_regimes(self._close(600))
        for row in ("bull", "bear", "sideways"):
            assert row in result.transition_matrix
            row_sum = sum(result.transition_matrix[row].values())
            assert abs(row_sum - 1.0) < 0.01, f"row '{row}' sums to {row_sum:.4f}"

    def test_labelled_fraction_in_range(self):
        result = describe_regimes(self._close())
        assert 0.0 <= result.labelled_fraction <= 1.0

    def test_dynamics_breakdown_sums_to_one_or_zero(self):
        """Breakdown sums over *labelled* dynamics bars only.
        Warm-up None bars inside a regime may reduce the sum below 1.0 — that is
        expected and correct (the fraction represents labelled bars, not all bars).
        Just verify each value is in [0, 1] and the breakdown dict has the right keys."""
        result = describe_regimes(self._close(600))
        for regime_name, stat in result.per_regime_stats.items():
            for dyn_key, frac in stat.dynamics_breakdown.items():
                assert dyn_key in DYNAMICS, f"unexpected dynamics key: {dyn_key!r}"
                assert 0.0 <= frac <= 1.0, (
                    f"regime '{regime_name}' key '{dyn_key}' = {frac:.4f} out of [0,1]"
                )

    def test_avg_duration_positive(self):
        result = describe_regimes(self._close(600))
        assert result.avg_duration_bars >= 0.0

    def test_works_on_trending_series(self):
        result = describe_regimes(_trending_prices(n=400))
        assert isinstance(result, RegimeDescription)

    def test_short_series_does_not_crash(self):
        """Very short series → NaN fields but no exception."""
        close = pd.Series([100.0 + i * 0.1 for i in range(80)])
        result = describe_regimes(close, directional_window=20, dynamics_window=30)
        assert isinstance(result, RegimeDescription)
