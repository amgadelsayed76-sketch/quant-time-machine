"""RC5 Section 6 — Strategy Robustness Scorer tests.

IS_PAPER = True | READ_ONLY = True
"""
from __future__ import annotations

import pytest
from quant.validation.robustness_scorer import RobustnessScorer, RobustnessScore


def _good_metrics() -> dict:
    return {
        "cagr": 0.18,
        "sharpe": 1.4,
        "sortino": 2.0,
        "max_drawdown": -0.08,
        "n_trades": 55,
        "win_rate": 0.58,
        "profit_factor": 1.8,
        "expectancy_r": 0.4,
        "significant": True,
    }


def _poor_metrics() -> dict:
    return {
        "cagr": 0.02,
        "sharpe": -0.1,
        "sortino": -0.1,
        "max_drawdown": -0.55,
        "n_trades": 8,
        "win_rate": 0.30,
        "profit_factor": 0.7,
        "expectancy_r": -0.3,
        "significant": False,
    }


class TestRobustnessScorer:

    def test_returns_robustness_score(self):
        scorer = RobustnessScorer()
        result = scorer.score(_good_metrics())
        assert isinstance(result, RobustnessScore)

    def test_total_in_range(self):
        scorer = RobustnessScorer()
        for metrics in [_good_metrics(), _poor_metrics()]:
            result = scorer.score(metrics)
            assert 0 <= result.total <= 100

    def test_good_metrics_score_higher_than_poor(self):
        scorer = RobustnessScorer()
        good = scorer.score(_good_metrics())
        poor = scorer.score(_poor_metrics())
        assert good.total > poor.total

    def test_nine_dimensions(self):
        scorer = RobustnessScorer()
        result = scorer.score(_good_metrics())
        assert len(result.dimensions) == 9

    def test_dimension_values_in_range(self):
        scorer = RobustnessScorer()
        result = scorer.score(_good_metrics())
        for name, val in result.dimensions.items():
            assert 0 <= val <= 10, f"{name}={val} out of range"

    def test_warnings_list_exists(self):
        scorer = RobustnessScorer()
        result = scorer.score(_good_metrics())
        assert isinstance(result.warnings, list)

    def test_poor_metrics_produce_warnings(self):
        scorer = RobustnessScorer()
        result = scorer.score(_poor_metrics())
        assert len(result.warnings) >= 2

    def test_as_dict_has_total(self):
        scorer = RobustnessScorer()
        d = scorer.score(_good_metrics()).as_dict()
        assert "total" in d
        assert "dimensions" in d

    def test_rolling_result_raises_stability_score(self):
        """Providing a stable rolling result should increase window_stability."""
        from types import SimpleNamespace
        scorer = RobustnessScorer()
        base = scorer.score(_good_metrics())

        stable_rolling = SimpleNamespace(
            n_windows=5,
            stability={"sharpe": 0.1, "cagr": 0.1},
            summary={},
        )
        with_rolling = scorer.score(_good_metrics(), rolling_result=stable_rolling)
        assert with_rolling.dimensions["window_stability"] >= base.dimensions["window_stability"]

    def test_sensitivity_result_scores_low_spread(self):
        """Low parameter sensitivity should yield high sensitivity score."""
        from types import SimpleNamespace
        scorer = RobustnessScorer()

        low_sens = SimpleNamespace(sensitivity_scores={"n_periods": 0.02, "block_size": 0.03})
        result = scorer.score(_good_metrics(), sensitivity_result=low_sens)
        assert result.dimensions["parameter_sensitivity"] >= 7

    def test_is_metrics_consistency_check(self):
        """OOS Sharpe near IS Sharpe should yield high out_of_sample_consistency."""
        scorer = RobustnessScorer()
        is_m = dict(_good_metrics(), sharpe=1.4)
        oos_m = dict(_good_metrics(), sharpe=1.3)  # 93% of IS
        result = scorer.score(oos_m, is_metrics=is_m)
        assert result.dimensions["out_of_sample_consistency"] >= 7

    def test_overfit_signal_when_oos_negative(self):
        """OOS Sharpe < 0 while IS > 0 should yield 0 and a warning."""
        scorer = RobustnessScorer()
        is_m = dict(_good_metrics(), sharpe=1.5)
        oos_m = dict(_good_metrics(), sharpe=-0.5)
        result = scorer.score(oos_m, is_metrics=is_m)
        assert result.dimensions["out_of_sample_consistency"] == 0
        assert any("overfit" in w.lower() for w in result.warnings)

    def test_sample_size_scores_long_history(self):
        scorer = RobustnessScorer()
        result = scorer.score(_good_metrics(), n_bars_total=5 * 252)
        assert result.dimensions["sample_size"] == 10

    def test_cost_sensitivity_scores_stable(self):
        scorer = RobustnessScorer()
        base = _good_metrics()
        # 2× costs drop CAGR by only 5% → not sensitive
        high = dict(base, cagr=base["cagr"] * 0.95)
        result = scorer.score(base, high_cost_metrics=high)
        assert result.dimensions["cost_sensitivity"] == 10
