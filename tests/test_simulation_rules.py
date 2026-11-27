"""The five fixed Time Machine rules, enforced on the Monte Carlo engine.

1 saved seed · 2 no candle unavailable at the decision · 3 conservative intrabar ·
4 costs and slippage · 5 confidence intervals and uncertainty.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from quant.data.local import demo_ohlcv
from quant.models.simulation import SimConfig
from quant.simulation.monte_carlo import MonteCarloEngine, wilson_interval


def _cfg(**kw) -> SimConfig:
    base = dict(symbol="T", entry_price=100.0, stop_price=95.0, target_price=110.0,
                n_periods=40, seed=5, block_size=10)
    base.update(kw)
    return SimConfig(**base)


def _bars(rel: tuple[float, float, float, float], n: int = 60, start: float = 100.0) -> pd.DataFrame:
    """Identical bars: open/high/low/close as multiples of the previous close (a stationary shape)."""
    o, h, l, c = rel
    rows, prev = [], start
    for _ in range(n + 1):
        rows.append((prev * o, prev * h, prev * l, prev * c))
        prev = prev * c
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"])
    df["volume"] = 1_000.0
    df.index = pd.bdate_range("2024-01-01", periods=len(df))
    return df


def _market() -> pd.DataFrame:
    return demo_ohlcv("DEMO-A", 500)


# ── 1. Saved seed ─────────────────────────────────────────────────────────────

class TestSeed:
    def test_every_run_is_logged_with_its_seed(self, tmp_path):
        engine = MonteCarloEngine(log_dir=tmp_path)
        df = _market()
        engine.run_from_ohlc(df, _cfg(entry_price=float(df.close.iloc[-1]), stop_price=float(df.close.iloc[-1]) * 0.9,
                                      target_price=float(df.close.iloc[-1]) * 1.1))
        engine.run_from_prices(df.close, _cfg(entry_price=float(df.close.iloc[-1]), stop_price=float(df.close.iloc[-1]) * 0.9,
                                              target_price=float(df.close.iloc[-1]) * 1.1, seed=None))
        lines = (tmp_path / "runs.jsonl").read_text(encoding="utf-8").splitlines()
        records = [json.loads(x) for x in lines]
        assert len(records) == 2
        assert all(isinstance(r["seed_used"], int) for r in records)
        assert records[0]["seed_used"] == 5                      # explicit seed kept
        assert records[1]["seed_used"] != 5                      # a random seed was drawn and stored

    def test_logged_seed_reproduces_the_result(self, tmp_path):
        engine = MonteCarloEngine(log_dir=tmp_path)
        df = _market()
        last = float(df.close.iloc[-1])
        first = engine.run_from_ohlc(df, _cfg(entry_price=last, stop_price=last * .9, target_price=last * 1.1, seed=None))
        seed = json.loads((tmp_path / "runs.jsonl").read_text(encoding="utf-8").splitlines()[0])["seed_used"]
        again = engine.run_from_ohlc(df, _cfg(entry_price=last, stop_price=last * .9, target_price=last * 1.1, seed=seed))
        assert again.prob_target_first == first.prob_target_first
        assert again.expected_r == first.expected_r
        assert again.history_uncertainty == first.history_uncertainty

    def test_logging_can_be_switched_off(self, tmp_path):
        engine = MonteCarloEngine(log_dir=None)
        df = _market()
        last = float(df.close.iloc[-1])
        engine.run_from_ohlc(df, _cfg(entry_price=last, stop_price=last * .9, target_price=last * 1.1))
        assert not list(tmp_path.iterdir())


# ── 2. No candle unavailable at the decision ─────────────────────────────────

class TestAsOf:
    def _run(self, df, as_of, **kw):
        last = float(df.close.loc[:as_of].iloc[-1])
        return MonteCarloEngine(log_dir=None).run_from_ohlc(
            df, _cfg(entry_price=last, stop_price=last * .9, target_price=last * 1.1, **kw), as_of=as_of)

    def test_later_bars_are_dropped_and_reported(self):
        df = _market()
        as_of = df.index[300]
        result = self._run(df, as_of)
        assert result.bars_used == 301 and result.bars_dropped_after_as_of == len(df) - 301
        assert result.data_as_of == str(as_of)

    def test_future_bars_cannot_change_the_result(self):
        df = _market()
        as_of = df.index[300]
        corrupted = df.copy()
        corrupted.loc[corrupted.index[301:], ["open", "high", "low", "close"]] = 1.0
        a, b = self._run(df, as_of), self._run(corrupted, as_of)
        assert a.prob_target_first == b.prob_target_first
        assert a.expected_r == b.expected_r
        assert a.history_uncertainty == b.history_uncertainty

    def test_close_only_path_also_honours_as_of(self):
        df = _market()
        as_of = df.index[300]
        corrupted = df.copy()
        corrupted.loc[corrupted.index[301:], "close"] = 1.0
        last = float(df.close.iloc[300])
        cfg = _cfg(entry_price=last, stop_price=last * .9, target_price=last * 1.1)
        engine = MonteCarloEngine(log_dir=None)
        assert (engine.run_from_prices(df.close, cfg, as_of=as_of).expected_r
                == engine.run_from_prices(corrupted.close, cfg, as_of=as_of).expected_r)

    def test_as_of_validation(self):
        df = _market()
        with pytest.raises(ValueError, match="no bars available"):
            MonteCarloEngine(log_dir=None).run_from_ohlc(df, _cfg(), as_of="2000-01-01")
        with pytest.raises(ValueError, match="DatetimeIndex"):
            MonteCarloEngine(log_dir=None).run_from_prices(df.close.reset_index(drop=True), _cfg(), as_of=5)


# ── 3. Intrabar: stop first when both touched; finer data used ───────────────

class TestIntrabar:
    engine = MonteCarloEngine(log_dir=None)

    def _run(self, rel, **kw):
        cfg = _cfg(transaction_cost_pct=0.0, slippage_pct=0.0, frictionless=True, **kw)
        return self.engine.run_from_ohlc(_bars(rel), cfg)

    def test_both_touched_in_one_bar_counts_as_stop(self):
        # every bar spans +20% and -10%: target 110 and stop 95 are both inside the first bar
        result = self._run((1.0, 1.20, 0.90, 1.0))
        assert result.prob_stop_first == 1.0 and result.prob_target_first == 0.0
        assert result.intrabar_mode == "ohlc_conservative"

    def test_target_only_wick_is_seen_and_wins(self):
        result = self._run((1.0, 1.12, 0.99, 1.0))
        assert result.prob_target_first == 1.0
        assert result.expected_r == pytest.approx(2.0)

    def test_wick_through_stop_is_seen_even_though_every_close_is_flat(self):
        df = _bars((1.0, 1.01, 0.94, 1.0))
        open_close = self.engine.run_from_prices(
            df.close, _cfg(transaction_cost_pct=0.0, slippage_pct=0.0, frictionless=True))
        ohlc = self.engine.run_from_ohlc(
            df, _cfg(transaction_cost_pct=0.0, slippage_pct=0.0, frictionless=True))
        assert open_close.intrabar_mode == "close_only" and open_close.prob_stop_first == 0.0
        assert ohlc.prob_stop_first == 1.0                       # close-only missed it entirely

    def test_gap_through_the_stop_fills_at_the_open(self):
        result = self._run((0.90, 0.91, 0.88, 0.89))             # opens at 90, stop is 95
        assert result.prob_stop_first == 1.0
        assert result.expected_r == pytest.approx(-2.0)          # (90 - 100) / 5, worse than -1R

    def test_close_only_results_are_labelled_not_conservative(self):
        result = self.engine.run(pd.Series(np.random.default_rng(1).normal(0, .01, 200)), _cfg())
        assert result.intrabar_mode == "close_only"
        assert result.summary()["intrabar_mode"] == "close_only"

    def test_ohlc_mode_supports_bootstrap_only(self):
        with pytest.raises(ValueError, match="bootstrap"):
            self.engine.run_from_ohlc(_market(), _cfg(method="parametric"))


# ── 4. Costs and slippage ─────────────────────────────────────────────────────

class TestCosts:
    def test_zero_costs_are_rejected_unless_labelled_diagnostic(self):
        with pytest.raises(ValueError, match="mandatory"):
            _cfg(transaction_cost_pct=0.0, slippage_pct=0.0)
        diag = _cfg(transaction_cost_pct=0.0, slippage_pct=0.0, frictionless=True)
        result = MonteCarloEngine(log_dir=None).run_from_ohlc(_bars((1.0, 1.12, 0.99, 1.0)), diag)
        assert result.frictionless is True and result.summary()["diagnostic_frictionless"] is True

    def test_default_run_charges_costs_both_sides(self):
        bars = _bars((1.0, 1.12, 0.99, 1.0))                     # always target first at 110
        engine = MonteCarloEngine(log_dir=None)
        free = engine.run_from_ohlc(bars, _cfg(transaction_cost_pct=0.0, slippage_pct=0.0, frictionless=True))
        real = engine.run_from_ohlc(bars, _cfg())                # 0.1% + 0.1% default
        assert free.expected_r == pytest.approx(2.0)
        assert real.expected_r == pytest.approx((10 - (100 + 110) * 0.002) / 5)
        assert real.frictionless is False
        assert real.prob_target_first == free.prob_target_first  # costs change P&L, not who touches first

    def test_either_cost_alone_is_enough(self):
        _cfg(transaction_cost_pct=0.0, slippage_pct=0.0005)
        _cfg(transaction_cost_pct=0.001, slippage_pct=0.0)


# ── 5. Confidence intervals and uncertainty ──────────────────────────────────

class TestUncertainty:
    def test_wilson_interval(self):
        lo, hi = wilson_interval(500, 1000)
        assert lo < 0.5 < hi and hi - lo == pytest.approx(0.062, abs=0.002)
        assert wilson_interval(0, 10_000)[0] == 0.0
        assert 0 < wilson_interval(0, 10_000)[1] < 0.001
        assert wilson_interval(0, 0) == [0.0, 1.0]

    def test_result_carries_both_intervals(self):
        df = _market()
        last = float(df.close.iloc[-1])
        result = MonteCarloEngine(log_dir=None).run_from_ohlc(
            df, _cfg(entry_price=last, stop_price=last * .85, target_price=last * 1.2, n_periods=60))
        lo, hi = result.prob_target_ci95
        assert lo <= result.prob_target_first <= hi
        assert hi - lo == pytest.approx(2 * 1.96 * np.sqrt(
            result.prob_target_first * (1 - result.prob_target_first) / 10_000), rel=0.15)
        hu = result.history_uncertainty
        assert hu["n_resamples"] == 30 and hu["history_bars"] == len(df) - 1
        assert hu["prob_target_p5"] <= hu["prob_target_p50"] <= hu["prob_target_p95"]
        assert hu["expected_r_p5"] <= hu["expected_r_p95"]
        summary = result.summary()
        assert "–" in summary["target_first_ci95_mc"] and "–" in summary["target_first_history_p5_p95"]

    def test_short_history_gives_a_wider_band_than_long_history(self):
        long_df = demo_ohlcv("DEMO-B", 1500)
        short_df = long_df.iloc[-90:]
        engine = MonteCarloEngine(log_dir=None)

        def band(df):
            last = float(df.close.iloc[-1])
            r = engine.run_from_ohlc(df, _cfg(entry_price=last, stop_price=last * .85,
                                              target_price=last * 1.15, n_periods=60))
            return r.history_uncertainty["prob_target_p95"] - r.history_uncertainty["prob_target_p5"]

        assert band(short_df) > 1.5 * band(long_df)

    def test_close_only_path_has_uncertainty_for_all_methods(self):
        rets = pd.Series(np.random.default_rng(3).normal(0.0005, 0.012, 600))
        for method in ("bootstrap", "parametric"):
            result = MonteCarloEngine(log_dir=None).run(rets, _cfg(method=method))
            assert result.history_uncertainty["n_resamples"] == 30
            assert result.prob_target_ci95 is not None

    def test_result_round_trips_through_json_with_all_fields(self):
        result = MonteCarloEngine(log_dir=None).run_from_ohlc(
            _market(), _cfg(entry_price=100, stop_price=90, target_price=115))
        data = json.loads(result.model_dump_json())
        for key in ("seed_used", "prob_target_ci95", "history_uncertainty", "intrabar_mode",
                    "data_as_of", "bars_used", "frictionless"):
            assert key in data
