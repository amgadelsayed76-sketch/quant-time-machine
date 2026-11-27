"""RC5 Section 8 — Portfolio Risk & Exposure Engine tests.

IS_PAPER = True | READ_ONLY = True
Covers:
  - correlation_matrix()   — pairwise Pearson correlation
  - rolling_correlation()  — rolling window correlation
  - stress_test()          — portfolio P&L under predefined scenarios
  - StressScenario         — dataclass fields and defaults
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quant.portfolio.exposure import (
    StressScenario,
    _BUILTIN_SCENARIOS,
    _resolve_shock,
    correlation_matrix,
    exposure_table,
    rolling_correlation,
    stress_test,
)


# ── helpers ──────────────────────────────────────────────────────────────────

def _price_series(n: int = 200, drift: float = 0.0, vol: float = 0.01,
                  seed: int = 42, start: str = "2023-01-02") -> pd.Series:
    rng = np.random.default_rng(seed)
    ret = rng.normal(drift, vol, n)
    prices = 100.0 * np.cumprod(1 + ret)
    idx = pd.date_range(start, periods=n, freq="B")
    return pd.Series(prices, index=idx)


def _make_tracker(positions: list[dict]) -> SimpleNamespace:
    """Minimal PortfolioTracker stub with positions and equity."""
    total_value = sum(p["value_usd"] for p in positions)

    pos_list = [
        SimpleNamespace(
            symbol=p["symbol"],
            market=p.get("market", "US"),
            currency=p.get("currency", "USD"),
        )
        for p in positions
    ]

    def value_usd(pos):
        for p in positions:
            if p["symbol"] == pos.symbol:
                return p["value_usd"]
        return 0.0

    return SimpleNamespace(positions=pos_list, equity=total_value, value_usd=value_usd)


# ── StressScenario dataclass ──────────────────────────────────────────────────

class TestStressScenario:

    def test_instantiation_defaults(self):
        s = StressScenario(name="test", description="desc", shocks={"US": -0.1})
        assert s.pnl_usd == 0.0
        assert s.pnl_pct == 0.0
        assert s.position_impacts == []

    def test_name_description_shocks_stored(self):
        shocks = {"Technology": -0.5, "US": -0.2}
        s = StressScenario(name="2008", description="Crisis", shocks=shocks)
        assert s.name == "2008"
        assert s.description == "Crisis"
        assert s.shocks == shocks

    def test_position_impacts_is_mutable_per_instance(self):
        s1 = StressScenario(name="a", description="", shocks={})
        s2 = StressScenario(name="b", description="", shocks={})
        s1.position_impacts.append({"x": 1})
        assert s2.position_impacts == []


# ── _resolve_shock ────────────────────────────────────────────────────────────

class TestResolveShock:

    def test_symbol_wins_over_sector(self):
        shock = _resolve_shock("NVDA", "Technology", "US",
                               {"NVDA": -0.3, "Technology": -0.5, "US": -0.1})
        assert shock == -0.3

    def test_sector_wins_over_market(self):
        shock = _resolve_shock("AAPL", "Technology", "US",
                               {"Technology": -0.5, "US": -0.1})
        assert shock == -0.5

    def test_market_fallback(self):
        shock = _resolve_shock("AAPL", "Technology", "US", {"US": -0.1})
        assert shock == -0.1

    def test_no_match_returns_zero(self):
        shock = _resolve_shock("XYZ", "Unknown", "UAE", {"US": -0.1})
        assert shock == 0.0


# ── correlation_matrix ────────────────────────────────────────────────────────

class TestCorrelationMatrix:

    def _two_series(self) -> dict[str, pd.Series]:
        return {"A": _price_series(seed=1), "B": _price_series(seed=2)}

    def test_returns_dataframe(self):
        result = correlation_matrix(self._two_series())
        assert isinstance(result, pd.DataFrame)

    def test_shape_is_n_by_n(self):
        prices = {"A": _price_series(seed=1), "B": _price_series(seed=2),
                  "C": _price_series(seed=3)}
        result = correlation_matrix(prices)
        assert result.shape == (3, 3)

    def test_diagonal_is_one(self):
        result = correlation_matrix(self._two_series())
        for sym in result.columns:
            assert abs(result.loc[sym, sym] - 1.0) < 1e-9

    def test_symmetric(self):
        prices = {"A": _price_series(seed=10), "B": _price_series(seed=20)}
        result = correlation_matrix(prices)
        assert abs(result.loc["A", "B"] - result.loc["B", "A"]) < 1e-12

    def test_values_in_minus_one_to_one(self):
        prices = {"A": _price_series(seed=5), "B": _price_series(seed=6)}
        result = correlation_matrix(prices)
        for col in result.columns:
            for row in result.index:
                v = result.loc[row, col]
                assert np.isnan(v) or -1.0 <= v <= 1.0 + 1e-9

    def test_accepts_dataframe_input(self):
        prices = {"A": _price_series(seed=1), "B": _price_series(seed=2)}
        df = pd.DataFrame(prices)
        result = correlation_matrix(df)
        assert isinstance(result, pd.DataFrame)
        assert result.shape == (2, 2)

    def test_raises_on_single_symbol(self):
        with pytest.raises(ValueError):
            correlation_matrix({"A": _price_series()})

    def test_raises_on_empty_input(self):
        with pytest.raises(ValueError):
            correlation_matrix({})

    def test_perfectly_correlated_series(self):
        s = _price_series(seed=99)
        result = correlation_matrix({"X": s, "Y": s})
        assert abs(result.loc["X", "Y"] - 1.0) < 1e-6

    def test_min_periods_produces_nan_when_too_few(self):
        s1 = _price_series(n=10, seed=1)
        s2 = _price_series(n=10, seed=2)
        result = correlation_matrix({"A": s1, "B": s2}, min_periods=50)
        assert np.isnan(result.loc["A", "B"])


# ── rolling_correlation ───────────────────────────────────────────────────────

class TestRollingCorrelation:

    def test_returns_series(self):
        a = _price_series(seed=1)
        b = _price_series(seed=2)
        result = rolling_correlation(a, b, window=30)
        assert isinstance(result, pd.Series)

    def test_same_length_as_common_index(self):
        a = _price_series(n=100, seed=1)
        b = _price_series(n=100, seed=2)
        result = rolling_correlation(a, b, window=20)
        assert len(result) == 100

    def test_warm_up_bars_are_nan(self):
        a = _price_series(n=100, seed=1)
        b = _price_series(n=100, seed=2)
        result = rolling_correlation(a, b, window=30, min_periods=30)
        assert result.iloc[:30].isna().all()

    def test_values_in_valid_range(self):
        a = _price_series(seed=11)
        b = _price_series(seed=22)
        result = rolling_correlation(a, b, window=30)
        valid = result.dropna()
        assert ((valid >= -1.0 - 1e-9) & (valid <= 1.0 + 1e-9)).all()

    def test_identical_series_gives_one(self):
        s = _price_series(seed=7)
        result = rolling_correlation(s, s, window=30)
        valid = result.dropna()
        assert (valid - 1.0).abs().max() < 1e-6

    def test_raises_on_no_common_index(self):
        a = _price_series(n=50, seed=1, start="2023-01-02")
        b = _price_series(n=50, seed=2, start="2025-01-02")
        with pytest.raises(ValueError):
            rolling_correlation(a, b, window=20)

    def test_partial_overlap_gives_shorter_result(self):
        a = _price_series(n=100, seed=1, start="2023-01-02")
        b = _price_series(n=50, seed=2, start="2023-01-02")
        result = rolling_correlation(a, b, window=20)
        assert len(result) == 50


# ── stress_test ───────────────────────────────────────────────────────────────

class TestStressTest:

    def _tracker(self):
        positions = [
            {"symbol": "NVDA", "value_usd": 10_000, "market": "US"},
            {"symbol": "AAPL", "value_usd": 5_000, "market": "US"},
            {"symbol": "EMPOWER", "value_usd": 3_000, "market": "UAE"},
        ]
        return _make_tracker(positions)

    def test_returns_list_of_stress_scenarios(self):
        results = stress_test(self._tracker())
        assert isinstance(results, list)
        assert all(isinstance(r, StressScenario) for r in results)

    def test_one_result_per_builtin_scenario(self):
        results = stress_test(self._tracker())
        assert len(results) == len(_BUILTIN_SCENARIOS)

    def test_pnl_usd_is_negative_for_market_crash(self):
        results = stress_test(self._tracker())
        crash_2008 = next(r for r in results if "2008" in r.name)
        assert crash_2008.pnl_usd < 0

    def test_pnl_pct_is_fraction_of_equity(self):
        tracker = self._tracker()
        results = stress_test(tracker)
        for r in results:
            if tracker.equity > 0:
                expected = r.pnl_usd / tracker.equity
                assert abs(r.pnl_pct - round(expected, 4)) < 1e-6

    def test_position_impacts_only_nonzero_shocks(self):
        results = stress_test(self._tracker())
        for r in results:
            for imp in r.position_impacts:
                assert imp["shock_pct"] != 0.0

    def test_uae_stress_hits_only_uae_positions(self):
        results = stress_test(self._tracker())
        uae_stress = next(r for r in results if "GCC" in r.name or "UAE" in r.name)
        symbols_hit = {imp["symbol"] for imp in uae_stress.position_impacts}
        assert "EMPOWER" in symbols_hit
        assert "NVDA" not in symbols_hit
        assert "AAPL" not in symbols_hit

    def test_extra_scenarios_appended(self):
        extra = [{"name": "Custom Shock", "description": "Test",
                  "shocks": {"US": -0.05}}]
        results = stress_test(self._tracker(), extra_scenarios=extra)
        assert len(results) == len(_BUILTIN_SCENARIOS) + 1
        assert results[-1].name == "Custom Shock"

    def test_symbol_level_shock_takes_priority(self):
        positions = [{"symbol": "NVDA", "value_usd": 10_000, "market": "US"}]
        tracker = _make_tracker(positions)
        extra = [{"name": "NVDA shock", "description": "",
                  "shocks": {"NVDA": -0.9, "US": -0.1}}]
        results = stress_test(tracker, extra_scenarios=extra)
        custom = results[-1]
        # NVDA should use -0.9 (symbol level), not -0.1 (market level)
        assert abs(custom.pnl_usd - (-9000.0)) < 1.0

    def test_sector_map_resolves_sector_shock(self):
        positions = [{"symbol": "NVDA", "value_usd": 10_000, "market": "US"}]
        tracker = _make_tracker(positions)
        sector_map = {"NVDA": "Technology"}
        extra = [{"name": "Tech shock", "description": "",
                  "shocks": {"Technology": -0.5}}]
        results = stress_test(tracker, sector_map=sector_map,
                              extra_scenarios=extra)
        custom = results[-1]
        assert abs(custom.pnl_usd - (-5000.0)) < 1.0

    def test_empty_portfolio_zero_pnl(self):
        tracker = _make_tracker([])
        results = stress_test(tracker)
        for r in results:
            assert r.pnl_usd == 0.0

    def test_position_impacts_sorted_by_pnl(self):
        """Impacts are sorted ascending by pnl_usd (worst first)."""
        results = stress_test(self._tracker())
        for r in results:
            if len(r.position_impacts) > 1:
                pnls = [imp["pnl_usd"] for imp in r.position_impacts]
                assert pnls == sorted(pnls)

    def test_no_positions_modified(self):
        """stress_test must not alter tracker state."""
        tracker = self._tracker()
        equity_before = tracker.equity
        stress_test(tracker)
        assert tracker.equity == equity_before

    def test_scenario_names_match_builtin_names(self):
        results = stress_test(self._tracker())
        result_names = [r.name for r in results]
        for scenario in _BUILTIN_SCENARIOS:
            assert scenario["name"] in result_names
