"""
Section 10 — Research Report Generator
Tests for render_json() and render_html() added to quant.review.report.

IS_PAPER=True  READ_ONLY=True
Uses a lightweight stub review dict — no run_review() call needed.
"""
from __future__ import annotations

import json

import pytest

from quant.review.report import render_html, render_json


# ── minimal stub review (matches the shape render() already uses) ─────────────

def _stub_review(
    *,
    adx_missing: list[str] | None = None,
    lookahead_violations: list | None = None,
    stale_days: int = 1,
) -> dict:
    """Minimal review dict sufficient for render_json / render_html."""
    return {
        "symbols": ["DEMO-A", "DEMO-B"],
        "coverage": {
            "us_symbols": ["DEMO-A"],
            "adx_present": ["DEMO-B"],
            "adx_missing": adx_missing or [],
            "timeframes_available": ["1D"],
            "timeframes_derived": ["1W"],
            "intraday_available": False,
        },
        "data": {
            "DEMO-A": {
                "bars": 500, "last": "2026-11-14", "stale_days": stale_days,
                "gaps_gt5d": 0, "zero_volume": 0, "moves_gt_25pct": 0,
                "outlier_bars": 0, "weekly_bars": 100,
            },
            "DEMO-B": {
                "bars": 400, "last": "2026-11-14", "stale_days": stale_days,
                "gaps_gt5d": 0, "zero_volume": 0, "moves_gt_25pct": 0,
                "outlier_bars": 0, "weekly_bars": 80,
            },
        },
        "monte_carlo": {
            "paths_when_100_requested": 10_000,
            "same_seed_identical": True,
            "prob_sum": 1.0,
            "reference_symbol": "DEMO-A",
            "prob_target_reference": 0.42,
            "prob_stop_reference": 0.35,
            "ci_p5_p95": (-0.5, 1.2),
            "prob_target_reference_ci95_mc": (0.39, 0.45),
            "prob_target_reference_history_p5_p95": (0.38, 0.46),
            "intrabar_mode": "conservative",
            "costs_pct_per_side": (0.001, 0.0005),
            "data_as_of": "2026-11-14",
            "seeds": {"reference": 19, "calibration": 42},
            "seed_sd_prob_target": 0.004,
            "binomial_se": 0.005,
            "calib_n": 50,
            "calib_gap_target": 0.02,
            "calib_gap_se": 0.03,
            "pred_target": 0.40,
            "real_target": 0.42,
            "pred_stop": 0.33,
            "real_stop": 0.35,
        },
        "smc": {
            "ob_horizon_bars": 10,
            "order_blocks": {
                "bullish": {"n": 80, "excess": 0.005, "se": 0.003, "hit": 0.55},
                "bearish": {"n": 70, "excess": -0.004, "se": 0.003, "hit": 0.52},
            },
            "sweeps": {"n": 60, "excess": 0.002, "se": 0.004, "hit": 0.50},
            "support": {"n": 120, "hold": 0.65},
            "resistance": {"n": 100, "hold": 0.60},
        },
        "walk_forward_pooled": {
            "trend_pullback": {
                "n": 200, "win": 0.45, "win_se": 0.035, "avg_r": 0.08,
                "avg_r_se": 0.04, "avg_r_ci95": (-0.01, 0.17),
                "pf": 1.3, "avg_sharpe": 0.6, "avg_sortino": 0.9, "worst_dd": -0.12,
            },
        },
        "cost_sensitivity": {
            "trend_pullback": {
                "zero":    {"avg_r": 0.12, "n": 200},
                "default": {"avg_r": 0.08, "n": 200},
                "double":  {"avg_r": 0.04, "n": 200},
            },
        },
        "lookahead_violations": lookahead_violations or [],
        "integrity": {
            "monte_carlo_min_paths": True,
            "monte_carlo_seed_reproducible": True,
            "monte_carlo_probabilities_sum_to_one": True,
            "monte_carlo_ci_ordered": True,
            "no_lookahead": True,
            "data_fresh": True,
            "no_zero_volume_or_gaps": True,
        },
    }


_THRESHOLDS = {
    "max_stale_days": 4,
    "min_pooled_trades": 150,
    "noise_sigma": 2.0,
    "anomalous_move_count": 5,
}


# ── render_json ───────────────────────────────────────────────────────────────


class TestRenderJson:
    def _call(self, **kw):
        return render_json(_stub_review(**kw), None, _THRESHOLDS, "2026-11-14")

    def test_returns_dict(self):
        assert isinstance(self._call(), dict)

    def test_is_json_serializable(self):
        result = self._call()
        dumped = json.dumps(result, default=str)
        assert isinstance(dumped, str)

    def test_envelope_schema_version(self):
        assert self._call()["schema_version"] == "1.0"

    def test_envelope_result_type(self):
        assert self._call()["result_type"] == "weekly_review"

    def test_envelope_source(self):
        assert self._call()["source"] == "quant-time-machine"

    def test_is_decision_input_always_false(self):
        assert self._call()["is_decision_input"] is False

    def test_is_decision_input_false_even_with_bad_data(self):
        # The guard must hold regardless of review content
        result = render_json(_stub_review(stale_days=100), None, _THRESHOLDS, "X")
        assert result["is_decision_input"] is False

    def test_ttl_seconds_positive(self):
        assert self._call()["ttl_seconds"] > 0

    def test_disclaimer_present(self):
        assert len(self._call()["disclaimer"]) > 10

    def test_result_contains_integrity(self):
        assert "integrity" in self._call()["result"]

    def test_result_contains_walk_forward(self):
        assert "walk_forward_pooled" in self._call()["result"]

    def test_result_contains_priorities(self):
        prio = self._call()["result"]["priorities"]
        assert isinstance(prio, list)

    def test_partial_true_when_adx_missing(self):
        r = render_json(_stub_review(adx_missing=["FERTIGLB"]), None, _THRESHOLDS, "2026-11-14")
        assert r["result"]["partial"] is True

    def test_partial_true_when_no_comparison(self):
        r = self._call()  # comparison=None
        assert r["result"]["partial"] is True

    def test_partial_false_when_complete(self):
        r = render_json(_stub_review(), {
            "baseline_date": "2026-11-07",
            "real_changes": 0,
            "integrity_regressions": [],
            "integrity_fixed": [],
            "changes": [],
            "compared": 10,
            "added_symbols": [],
            "removed_symbols": [],
        }, _THRESHOLDS, "2026-11-14")
        assert r["result"]["partial"] is False

    def test_comparison_summary_none_when_no_comparison(self):
        assert self._call()["result"]["comparison_summary"] is None

    def test_comparison_summary_present_when_comparison(self):
        fake_comparison = {
            "baseline_date": "2026-11-07",
            "real_changes": 1,
            "integrity_regressions": [],
            "integrity_fixed": [],
            "changes": [],
            "compared": 10,
            "added_symbols": [],
            "removed_symbols": [],
        }
        r = render_json(_stub_review(), fake_comparison, _THRESHOLDS, "2026-11-14")
        assert r["result"]["comparison_summary"]["baseline_date"] == "2026-11-07"

    def test_today_label_in_as_of(self):
        r = render_json(_stub_review(), None, _THRESHOLDS, "2026-11-21")
        assert r["as_of"] == "2026-11-21"

    def test_monte_carlo_summary_has_paths(self):
        mc = self._call()["result"]["monte_carlo_summary"]
        assert mc["paths_when_100_requested"] == 10_000

    def test_symbol_is_star(self):
        assert self._call()["symbol"] == "*"


# ── render_html ───────────────────────────────────────────────────────────────


class TestRenderHtml:
    def _call(self, **kw):
        return render_html(_stub_review(**kw), None, _THRESHOLDS, "2026-11-14")

    def test_returns_string(self):
        assert isinstance(self._call(), str)

    def test_is_valid_html_starts_doctype(self):
        assert self._call().startswith("<!doctype html>")

    def test_contains_title(self):
        assert "<title>" in self._call()

    def test_contains_today_label(self):
        assert "2026-11-14" in self._call()

    def test_direction_rtl(self):
        assert "dir='rtl'" in self._call()

    def test_contains_integrity_section(self):
        assert "١. ملخص السلامة" in self._call()

    def test_contains_data_quality_section(self):
        assert "٢. جودة البيانات" in self._call()

    def test_contains_monte_carlo_section(self):
        assert "٣. سلامة Monte Carlo" in self._call()

    def test_contains_walk_forward_section(self):
        assert "٥. Walk-Forward" in self._call()

    def test_contains_priorities_section(self):
        assert "٩. أولويات الأسبوع القادم" in self._call()

    def test_contains_disclaimer(self):
        html = self._call()
        assert "disclaimer" in html
        assert "IS_PAPER=True" in html

    def test_symbols_appear_in_data_table(self):
        html = self._call()
        assert "DEMO-A" in html
        assert "DEMO-B" in html

    def test_no_comparison_says_baseline(self):
        assert "خط الأساس" in self._call()

    def test_with_comparison_shows_baseline_date(self):
        fake_comparison = {
            "baseline_date": "2026-11-07",
            "real_changes": 0,
            "integrity_regressions": [],
            "integrity_fixed": [],
            "changes": [],
            "compared": 10,
            "added_symbols": [],
            "removed_symbols": [],
        }
        html = render_html(_stub_review(), fake_comparison, _THRESHOLDS, "2026-11-14")
        assert "2026-11-07" in html

    def test_xss_escaping(self):
        """Symbol names with HTML chars must be escaped."""
        r = _stub_review()
        r["data"]["<script>alert(1)</script>"] = dict(list(r["data"].values())[0])
        html = render_html(r, None, _THRESHOLDS, "2026-11-14")
        assert "<script>" not in html
        assert "&lt;script&gt;" in html

    def test_adx_missing_shown_in_coverage(self):
        html = render_html(
            _stub_review(adx_missing=["FERTIGLB"]), None, _THRESHOLDS, "2026-11-14"
        )
        assert "FERTIGLB" in html

    def test_lookahead_violations_shown(self):
        html = render_html(
            _stub_review(lookahead_violations=[("DEMO-A", "leaky")]),
            None, _THRESHOLDS, "2026-11-14",
        )
        assert "look-ahead" in html

    def test_html_closes_properly(self):
        assert self._call().endswith("</html>")

    def test_no_unclosed_table_tags(self):
        html = self._call()
        assert html.count("<table>") == html.count("</table>")

    def test_skipped_short_history_shown(self):
        r = _stub_review()
        r["skipped_short_history"] = {"NEW": 128}
        r["min_bars_for_measurements"] = 300
        html = render_html(r, None, _THRESHOLDS, "2026-11-14")
        assert "NEW" in html
