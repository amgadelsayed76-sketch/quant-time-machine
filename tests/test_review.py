"""Weekly review: measurements, baseline comparison, report and CLI."""
from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
import pytest

from quant.backtesting import BacktestConfig
from quant.data.local import demo_ohlcv
from quant.review.compare import NOISE, REAL, UNKNOWN, compare, flatten_metrics
from quant.review.measure import (
    coverage, data_quality, lookahead_checks, run_review,
)
from quant.review.report import priorities, render
from quant.review.runner import CORE_CHECKS, find_baseline, main, run_weekly_review

TODAY = pd.Timestamp("2026-11-14")
SMALL_GRIDS = {
    "trend_pullback": {"rsi_max": [40, 50]},
    "support_bounce": {"touch_tol": [0.01, 0.02]},
    "smart_money_ob": {"reward_risk": [2.0, 3.0]},
}
FAST = dict(calib_step=150, calib_start=300, la_step=150, la_tail=600, la_start=300, sr_start=300)


@pytest.fixture(scope="module")
def frames():
    return {s: demo_ohlcv(s, 650) for s in ("DEMO-A", "DEMO-B")}


@pytest.fixture(scope="module")
def review(frames):
    return run_review(frames, TODAY, BacktestConfig.from_yaml(), SMALL_GRIDS,
                      expected_adx=["FERTIGLB"], **FAST)


# ── Measurements ──────────────────────────────────────────────────────────────

class TestMeasurements:
    def test_data_quality_flags_problems(self):
        df = demo_ohlcv("DEMO-A", 100)
        df = df.drop(df.index[40:50])
        df.iloc[60, df.columns.get_loc("volume")] = 0
        df.iloc[70, df.columns.get_loc("close")] *= 1.0   # untouched control
        q = data_quality({"X": df}, df.index[-1] + pd.Timedelta(days=3))["X"]
        assert q["gaps_gt5d"] == 1 and q["zero_volume"] == 1 and q["stale_days"] == 3
        assert q["bars"] == 90 and q["weekly_bars"] > 15

    def test_coverage_reports_missing_adx(self):
        cov = coverage({"NVDA": 1, "EMPOWER": 1, "XYZ.AD": 1}, ["FERTIGLB", "EMPOWER"])
        assert cov["adx_present"] == ["EMPOWER", "XYZ.AD"]
        assert cov["adx_missing"] == ["FERTIGLB"]
        assert cov["us_symbols"] == ["NVDA"]
        assert cov["intraday_available"] is False

    def test_short_history_symbol_is_skipped_not_fatal(self, frames):
        # a recently listed symbol (like SPCX/CBRS) must not crash the whole review
        mixed = dict(frames, SHORT=demo_ohlcv("SHORT", 128))
        r = run_review(mixed, TODAY, BacktestConfig.from_yaml(), SMALL_GRIDS, expected_adx=[], **FAST)
        assert r["skipped_short_history"] == {"SHORT": 128}
        assert "SHORT" in r["data"] and "SHORT" in r["symbols"]            # still in the data-quality table
        assert all("SHORT" not in per for per in r["walk_forward_by_symbol"].values())
        assert "SHORT (128" in render(r, None, TestReport.thresholds, "2026-11-14")

    def test_all_short_history_is_a_clear_error(self):
        with pytest.raises(ValueError, match="needs"):
            run_review({"A": demo_ohlcv("A", 100)}, TODAY, BacktestConfig.from_yaml(), SMALL_GRIDS)

    def test_review_sections_and_integrity(self, review):
        for key in ("coverage", "data", "monte_carlo", "smc", "walk_forward_pooled",
                    "cost_sensitivity", "lookahead_violations", "integrity"):
            assert key in review
        assert all(review["integrity"][k] for k in CORE_CHECKS)
        assert review["lookahead_violations"] == []
        assert review["monte_carlo"]["paths_when_100_requested"] == 10_000
        assert review["monte_carlo"]["calib_n"] > 0
        assert set(review["walk_forward_pooled"]) == set(SMALL_GRIDS)

    def test_review_is_json_serialisable_and_deterministic(self, frames, review):
        json.dumps(review, default=str)
        again = run_review(frames, TODAY, BacktestConfig.from_yaml(), SMALL_GRIDS,
                           expected_adx=["FERTIGLB"], **FAST)
        assert again == review

    def test_stale_data_fails_freshness_not_core_checks(self, frames):
        late = run_review(frames, TODAY + pd.Timedelta(days=30), BacktestConfig.from_yaml(),
                          SMALL_GRIDS, **FAST)
        assert late["integrity"]["data_fresh"] is False
        assert all(late["integrity"][k] for k in CORE_CHECKS)

    def test_empty_universe_is_rejected(self):
        with pytest.raises(ValueError, match="no price data"):
            run_review({}, TODAY)

    def test_lookahead_check_catches_a_leaking_strategy(self, frames):
        def leaky(df):
            from quant.backtesting.engine import make_signals
            entry = df["close"].shift(-1) > df["close"]      # peeks one bar ahead
            return make_signals(df.index, entry, df["close"] * 0.95, target_rr=2.0)

        found = lookahead_checks({"DEMO-A": frames["DEMO-A"]}, tail=600, step=150, start=300,
                                 strategies={"leaky": leaky})
        assert found and found[0][1] == "leaky"


# ── Comparison ────────────────────────────────────────────────────────────────

def _fake(avg_r=0.0, se=0.1, gap=0.05, gap_se=0.05, integrity_ok=True):
    return {
        "date": "x", "symbols": ["A", "B"],
        "walk_forward_pooled": {"s": {"n": 50, "win": 0.4, "win_se": 0.07, "avg_r": avg_r,
                                      "avg_r_se": se, "avg_sharpe": 0.1, "worst_dd": -0.02}},
        "monte_carlo": {"calib_gap_target": gap, "calib_gap_se": gap_se, "seed_sd_prob_target": 0.005},
        "smc": {"order_blocks": {"bullish": {"excess": 0.0, "se": 0.01},
                                 "bearish": {"excess": 0.0, "se": 0.01}},
                "sweeps": {"excess": 0.0, "se": 0.004},
                "support": {"hold": 0.3, "se": 0.09}, "resistance": {"hold": 0.3, "se": 0.09}},
        "cost_sensitivity": {"s": {"default": {"avg_r": 0.05}}},
        "integrity": {"no_lookahead": integrity_ok, "data_fresh": True},
    }


class TestCompare:
    def test_identical_reviews_have_no_real_change(self):
        result = compare(_fake(), _fake())
        assert result["real_changes"] == 0
        assert all(c["delta"] == 0 for c in result["changes"])

    def test_change_inside_noise_is_not_real(self):
        result = compare(_fake(avg_r=0.2), _fake(avg_r=0.0))     # threshold 2*sqrt(.1^2+.1^2) = 0.283
        change = next(c for c in result["changes"] if c["name"] == "wf.s.avg_r")
        assert change["status"] == NOISE and change["delta"] == pytest.approx(0.2)

    def test_change_beyond_noise_is_real(self):
        result = compare(_fake(avg_r=0.5), _fake(avg_r=0.0))
        change = result["changes"][0]
        assert change["name"] == "wf.s.avg_r" and change["status"] == REAL
        assert result["real_changes"] == 1

    def test_metrics_without_standard_error_are_unmeasurable(self):
        result = compare(_fake(), _fake())
        sharpe = next(c for c in result["changes"] if c["name"] == "wf.s.sharpe")
        assert sharpe["status"] == UNKNOWN and sharpe["threshold"] is None

    def test_integrity_regression_and_fix(self):
        assert compare(_fake(integrity_ok=False), _fake())["integrity_regressions"] == ["no_lookahead"]
        assert compare(_fake(), _fake(integrity_ok=False))["integrity_fixed"] == ["no_lookahead"]

    def test_symbol_changes_are_reported(self):
        new = _fake(); new["symbols"] = ["A", "C"]
        result = compare(new, _fake())
        assert result["added_symbols"] == ["C"] and result["removed_symbols"] == ["B"]

    def test_missing_sections_are_tolerated(self):
        assert flatten_metrics({}) == {}
        assert compare({"symbols": []}, {"symbols": []})["compared"] == 0

    def test_input_not_mutated(self):
        a, b = _fake(0.5), _fake(0.0)
        before = copy.deepcopy((a, b))
        compare(a, b)
        assert (a, b) == before


# ── Report ────────────────────────────────────────────────────────────────────

class TestReport:
    thresholds = {"max_stale_days": 4, "min_pooled_trades": 150, "noise_sigma": 2.0,
                  "anomalous_move_count": 5}

    def test_report_sections_and_partial_status(self, review):
        md = render(review, None, self.thresholds, "2026-11-14")
        for heading in ("## 1. ملخص الحالة", "## 3. سلامة Monte Carlo", "## 5. Walk-Forward",
                        "## 8. التغيّر عن خط الأساس", "## 9. أولويات الأسبوع القادم"):
            assert heading in md
        assert "جزئية" in md and "ADX" in md and "لا خط أساس" in md
        assert "هذا التقرير هو خط الأساس" in md
        assert "ليست توصية شراء أو بيع" in md

    def test_known_data_limits_are_printed_for_present_symbols_only(self, review):
        limits = {"DEMO-A": "short history on purpose", "ZZZ": "not in this review"}
        md = render(review, None, self.thresholds, "2026-11-14", known_limits=limits)
        assert "ملاحظات معروفة على البيانات" in md and "short history on purpose" in md
        assert "not in this review" not in md

    def test_zero_volume_check_names_the_symbols_behind_it(self, review):
        r = copy.deepcopy(review)
        r["integrity"]["no_zero_volume_or_gaps"] = False
        r["data"]["DEMO-A"]["zero_volume"] = 29
        r["data"]["DEMO-B"]["gaps_gt5d"] = 1
        md = render(r, None, self.thresholds, "2026-11-14", known_limits={"DEMO-A": "known vendor gaps"})
        line = next(l for l in md.splitlines() if "لا ثغرات ولا شموع بلا حجم" in l)
        assert "DEMO-A (حجم صفر 29 — معروف)" in line and "DEMO-B (ثغرات >5 أيام 1)" in line
        assert "فحص جودة بيانات" in line

    def test_no_known_limits_means_no_section(self, review):
        assert "ملاحظات معروفة" not in render(review, None, self.thresholds, "2026-11-14")

    def test_comparison_section(self, review):
        worse = copy.deepcopy(review)
        worse["walk_forward_pooled"]["trend_pullback"]["avg_r"] = 5.0
        worse["walk_forward_pooled"]["trend_pullback"]["avg_r_se"] = 0.01
        base = copy.deepcopy(review)
        base["date"] = "2026-11-07"
        md = render(worse, compare(worse, base), self.thresholds, "2026-11-14")
        assert "2026-11-07" in md and "تغيّر حقيقي" in md and "trend_pullback" in md

    def test_priorities_ordering_and_limit(self, review):
        broken = copy.deepcopy(review)
        broken["integrity"]["no_lookahead"] = False
        broken["data"]["DEMO-A"]["stale_days"] = 99
        items = priorities(broken, None, self.thresholds)
        assert len(items) == 3
        assert items[0].startswith("إصلاح فوري") and "تحديث البيانات" in items[1]

    def test_priorities_always_include_adx_and_sample_size(self, review):
        joined = " ".join(priorities(review, None, self.thresholds))
        assert "ADX" in joined


# ── Runner / CLI ──────────────────────────────────────────────────────────────

@pytest.fixture()
def project(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    for s in ("AAA", "BBB"):
        demo_ohlcv(f"DEMO-{s}", 650).to_csv(raw / f"{s}.csv")
    (raw / "bad.csv").write_text("date,open\n2026-01-01,1\n", encoding="utf-8")
    config = {"thresholds": {"max_stale_days": 4}, "walk_forward_grids": SMALL_GRIDS,
              "expected_adx_symbols": ["FERTIGLB"]}
    return raw, tmp_path / "reports", config


class TestRunner:
    def test_writes_reports_and_compares_with_previous(self, project):
        raw, reports, config = project
        r1, c1, j1, m1 = run_weekly_review(pd.Timestamp("2026-11-07"), raw, reports, config, **FAST)
        assert c1 is None and j1.name == "2026-11-07.json" and m1.exists()
        assert r1["symbols"] == ["AAA", "BBB"]                    # bad.csv skipped, not fatal

        r2, c2, j2, _ = run_weekly_review(pd.Timestamp("2026-11-14"), raw, reports, config, **FAST)
        assert c2["baseline_date"] == "2026-11-07"
        assert c2["real_changes"] == 0                             # identical data -> no change
        assert json.loads(j2.read_text(encoding="utf-8"))["date"] == "2026-11-14"

    def test_rerun_same_day_does_not_compare_with_itself(self, project):
        raw, reports, config = project
        run_weekly_review(pd.Timestamp("2026-11-14"), raw, reports, config, **FAST)
        assert find_baseline(reports, "2026-11-14") is None
        _, comparison, _, _ = run_weekly_review(pd.Timestamp("2026-11-14"), raw, reports, config, **FAST)
        assert comparison is None

    def test_cli_exit_codes(self, project, monkeypatch, capsys):
        raw, reports, config = project
        import quant.review.runner as runner
        monkeypatch.setattr(runner, "get_monitoring_config", lambda: {"weekly_review": config})
        monkeypatch.setattr(runner, "run_review", lambda *a, **k: run_review(*a, **{**k, **FAST}))
        args = ["--today", "2026-11-14", "--raw", str(raw), "--out", str(reports), "--no-refresh"]
        assert main(args) == 0
        out = capsys.readouterr().out
        assert "integrity: OK" in out and "first report" in out

        real = runner.run_review

        def broken(*a, **k):
            review = real(*a, **k)
            review["integrity"]["no_lookahead"] = False
            return review

        monkeypatch.setattr(runner, "run_review", broken)
        assert main(args) == 1
        assert "FAILED -> no_lookahead" in capsys.readouterr().out

    def test_refresh_failure_falls_back_to_files_on_disk(self, project, monkeypatch):
        raw, reports, config = project
        monkeypatch.setattr("quant.data.yahoo.download", lambda symbols, out_dir=None: {})
        review, *_ = run_weekly_review(pd.Timestamp("2026-11-14"), raw, reports, config,
                                       refresh=True, **FAST)
        assert review["symbols"] == ["AAA", "BBB"]

    def test_ibkr_exported_files_are_never_refreshed_from_yahoo(self, project, monkeypatch):
        # MP-036: a file with an IBKR provenance (UAE symbols) must be skipped by the Yahoo refresh
        raw, reports, config = project
        (raw / "BBB.provenance.json").write_text(json.dumps({"symbol": "BBB", "source": "ibkr"}), encoding="utf-8")
        asked = {}
        monkeypatch.setattr("quant.data.yahoo.download",
                            lambda symbols, out_dir=None: asked.setdefault("symbols", list(symbols)) and {})
        review, _, _, md_path = run_weekly_review(pd.Timestamp("2026-11-14"), raw, reports, config,
                                                  refresh=True, **FAST)
        assert sorted(asked["symbols"], key=str.upper) == ["AAA", "bad"]   # BBB (IBKR) was not requested from Yahoo
        assert review["external_source_symbols"] == ["BBB"]
        assert "مصدرها IBKR" in md_path.read_text(encoding="utf-8") and "BBB" in md_path.read_text(encoding="utf-8")

    def test_yahoo_provenance_or_none_still_refreshes(self, project, monkeypatch):
        raw, reports, config = project
        (raw / "BBB.provenance.json").write_text(json.dumps({"symbol": "BBB", "source": "yahoo"}), encoding="utf-8")
        asked = {}
        monkeypatch.setattr("quant.data.yahoo.download",
                            lambda symbols, out_dir=None: asked.setdefault("symbols", list(symbols)) and {})
        run_weekly_review(pd.Timestamp("2026-11-14"), raw, reports, config, refresh=True, **FAST)
        assert sorted(asked["symbols"], key=str.upper) == ["AAA", "bad", "BBB"]    # all three are requested

    def test_no_data_is_an_error(self, tmp_path):
        with pytest.raises(ValueError, match="no price data"):
            run_weekly_review(pd.Timestamp("2026-11-14"), tmp_path, tmp_path / "r", {})

    def test_no_order_functionality(self):
        from pathlib import Path
        import quant.review as pkg
        source = " ".join(p.read_text(encoding="utf-8").lower()
                          for p in Path(pkg.__file__).parent.glob("*.py"))
        for forbidden in ("submit_order", "place_order", "create_order", "tradingclient"):
            assert forbidden not in source
