"""Phase 6 tests — backtesting engine, metrics, strategies, walk-forward."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.backtesting import (
    STRATEGIES, Backtester, BacktestConfig, compare_strategies, compute_metrics,
    make_signals, run_backtest, walk_forward,
)
from quant.backtesting.metrics import InsufficientTradesWarning
from quant.backtesting.walk_forward import window_bounds


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _bars(rows: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"])
    df["volume"] = 1_000_000.0
    df.index = pd.date_range("2023-01-02", periods=len(df), freq="B")
    return df


FLAT = (100.0, 101.0, 99.0, 100.0)


def _signal(df, bar: int | list[int], stop: float, target: float | None = None,
            target_rr: float | None = None) -> pd.DataFrame:
    entry = pd.Series(False, index=df.index)
    entry.iloc[bar] = True
    return make_signals(df.index, entry, pd.Series(stop, index=df.index),
                        target=None if target is None else pd.Series(target, index=df.index),
                        target_rr=target_rr)


def _plain(**kwargs) -> BacktestConfig:
    """No costs, single entry, no position cap: P&L is easy to compute by hand."""
    defaults = dict(initial_capital=100_000.0, commission_per_trade=0.0, slippage_pct=0.0,
                    entry_parts=1, max_position_pct=1.0, allow_frictionless=True)
    defaults.update(kwargs)
    return BacktestConfig(**defaults)


def _market(n=1500, seed=1, drift=0.0005) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.cumprod(1 + rng.normal(drift, 0.012, n))
    open_ = np.concatenate([[close[0]], close[:-1]]) * (1 + rng.normal(0, 0.002, n))
    high = np.maximum(open_, close) * (1 + abs(rng.normal(0, 0.004, n)))
    low = np.minimum(open_, close) * (1 - abs(rng.normal(0, 0.004, n)))
    return pd.DataFrame({
        "open": open_, "high": high, "low": low, "close": close,
        "volume": rng.integers(1_000_000, 5_000_000, n).astype(float),
    }, index=pd.date_range("2018-01-01", periods=n, freq="B"))


def _equity(values):
    return pd.Series(values, index=pd.date_range("2023-01-01", periods=len(values), freq="B"),
                     dtype=float)


# ── Metrics ───────────────────────────────────────────────────────────────────

class TestMetrics:
    def test_cagr_doubling_in_one_year(self):
        eq = pd.Series([100.0, 200.0], index=pd.to_datetime(["2022-01-01", "2023-01-01"]))
        assert compute_metrics(eq, pd.DataFrame())["cagr"] == pytest.approx(1.0, abs=0.01)

    def test_max_drawdown_and_duration(self):
        m = compute_metrics(_equity([100, 110, 88, 99, 105, 120]), pd.DataFrame())
        assert m["max_drawdown"] == pytest.approx(-0.2)
        assert m["max_drawdown_days"] == 3

    def test_flat_equity(self):
        m = compute_metrics(_equity([10_000] * 100), pd.DataFrame())
        assert m["sharpe"] == 0 and m["sortino"] == 0 and m["max_drawdown"] == 0

    def test_sharpe_and_sortino_known_values(self):
        eq = _equity([100, 101, 100.495, 101.49995])   # returns +1%, -0.5%, +1%
        r = np.array([0.01, -0.005, 0.01])
        m = compute_metrics(eq, pd.DataFrame())
        assert m["sharpe"] == pytest.approx(r.mean() / r.std(ddof=1) * np.sqrt(252), abs=0.01)
        downside = np.sqrt((np.minimum(r, 0) ** 2).mean())
        assert m["sortino"] == pytest.approx(r.mean() / downside * np.sqrt(252), abs=0.01)

    def test_trade_statistics(self):
        trades = pd.DataFrame({"pnl": [100, -50, 200, -30, 150],
                               "pnl_r": [1.0, -0.5, 2.0, -0.3, 1.5]})
        m = compute_metrics(_equity([10000, 10100, 10050, 10250, 10220, 10370]), trades)
        assert m["n_trades"] == 5
        assert m["win_rate"] == pytest.approx(0.6)
        assert m["profit_factor"] == pytest.approx(450 / 80, abs=0.001)
        assert m["expectancy_r"] == pytest.approx(0.74)
        assert m["avg_win"] == pytest.approx(150) and m["avg_loss"] == pytest.approx(-40)
        assert m["significant"] is False

    def test_no_losing_trades(self):
        m = compute_metrics(_equity([100, 101, 102]), pd.DataFrame({"pnl": [1.0, 1.0]}))
        assert m["profit_factor"] == float("inf")
        assert m["sortino"] == float("inf")


# ── Engine: execution ─────────────────────────────────────────────────────────

class TestExecution:
    def test_enters_at_next_open_and_hits_target(self):
        df = _bars([FLAT, FLAT, (102, 103, 101, 102), (102, 115, 101, 114), FLAT])
        result = run_backtest(df, _signal(df, 1, stop=97.0, target=112.0), _plain())
        trade = result.trades.iloc[0]
        assert trade["entry_time"] == df.index[2]
        assert trade["entry_price"] == 102.0
        assert (trade["exit_time"], trade["exit_price"], trade["result"]) == (df.index[3], 112.0, "target")
        # 1% of 100k risked over $5 per share = 200 shares; +$10 each
        assert trade["shares"] == pytest.approx(200)
        assert trade["pnl"] == pytest.approx(2000)
        assert trade["pnl_r"] == pytest.approx(2.0)
        assert trade["return_pct"] == pytest.approx(0.02)
        assert result.equity.iloc[-1] == pytest.approx(102_000)

    def test_stop_loss_is_minus_one_r(self):
        df = _bars([FLAT, FLAT, FLAT, (100, 100, 94, 95), FLAT])
        result = run_backtest(df, _signal(df, 1, stop=95.0, target=110.0), _plain())
        trade = result.trades.iloc[0]
        assert (trade["exit_price"], trade["result"]) == (95.0, "stop")
        assert trade["pnl"] == pytest.approx(-1000)
        assert trade["pnl_r"] == pytest.approx(-1.0)

    def test_stop_wins_when_bar_touches_both(self):
        df = _bars([FLAT, FLAT, FLAT, (100, 115, 94, 100), FLAT])
        result = run_backtest(df, _signal(df, 1, stop=95.0, target=110.0), _plain())
        assert result.trades.iloc[0]["result"] == "stop"

    def test_gap_through_stop_fills_at_open(self):
        df = _bars([FLAT, FLAT, FLAT, (90, 91, 89, 90), FLAT])
        result = run_backtest(df, _signal(df, 1, stop=95.0, target=110.0), _plain())
        trade = result.trades.iloc[0]
        assert trade["exit_price"] == 90.0
        assert trade["pnl_r"] == pytest.approx(-2.0)

    def test_gap_over_target_fills_at_open(self):
        df = _bars([FLAT, FLAT, FLAT, (115, 116, 114, 115), FLAT])
        result = run_backtest(df, _signal(df, 1, stop=95.0, target=110.0), _plain())
        assert result.trades.iloc[0]["exit_price"] == 115.0

    def test_exit_can_happen_on_entry_bar(self):
        df = _bars([FLAT, FLAT, (100, 100, 94, 96), FLAT])
        result = run_backtest(df, _signal(df, 1, stop=95.0, target=110.0), _plain())
        trade = result.trades.iloc[0]
        assert trade["entry_time"] == trade["exit_time"] == df.index[2]
        assert trade["bars_held"] == 0

    def test_target_rr_is_measured_from_fill(self):
        df = _bars([FLAT, FLAT, (104, 105, 103, 104), (104, 130, 103, 125), FLAT])
        result = run_backtest(df, _signal(df, 1, stop=96.0, target_rr=3.0), _plain())
        trade = result.trades.iloc[0]
        assert trade["target"] == pytest.approx(104 + 3 * 8)
        assert trade["pnl_r"] == pytest.approx(3.0)

    def test_open_position_closed_at_last_close(self):
        df = _bars([FLAT, FLAT, FLAT, (100, 104, 99, 103)])
        result = run_backtest(df, _signal(df, 1, stop=95.0, target=110.0), _plain())
        trade = result.trades.iloc[0]
        assert (trade["result"], trade["exit_price"]) == ("end_of_data", 103.0)

    def test_time_exit(self):
        df = _bars([FLAT] * 3 + [(100, 102, 99, 101)] * 5)
        result = run_backtest(df, _signal(df, 1, stop=95.0, target=110.0),
                              _plain(max_holding_bars=3))
        trade = result.trades.iloc[0]
        assert (trade["result"], trade["bars_held"]) == ("time", 3)

    def test_equity_marked_to_market(self):
        df = _bars([FLAT, FLAT, FLAT, (100, 106, 99, 105), (105, 106, 102, 103), FLAT])
        result = run_backtest(df, _signal(df, 1, stop=95.0, target=110.0), _plain())
        assert result.equity.iloc[2] == pytest.approx(100_000)
        assert result.equity.iloc[3] == pytest.approx(101_000)   # 200 shares x +$5
        assert result.equity.iloc[4] == pytest.approx(100_600)

    def test_signal_on_last_bar_never_trades(self):
        df = _bars([FLAT] * 5)
        result = run_backtest(df, _signal(df, 4, stop=95.0, target=110.0), _plain())
        assert result.trades.empty
        assert (result.equity == 100_000).all()

    def test_one_position_at_a_time(self):
        df = _bars([FLAT] * 8)
        result = run_backtest(df, _signal(df, [1, 2, 3], stop=95.0, target=110.0), _plain())
        assert len(result.trades) == 1


# ── Engine: sizing, costs and risk rules ──────────────────────────────────────

class TestSizingAndRisk:
    def test_position_cap(self):
        df = _bars([FLAT] * 5)
        result = run_backtest(df, _signal(df, 1, stop=95.0, target=110.0),
                              _plain(max_position_pct=0.10))
        assert result.trades.iloc[0]["shares"] == pytest.approx(100)   # $10k / $100

    def test_costs(self):
        df = _bars([FLAT, FLAT, FLAT, (100, 100, 94, 95), FLAT])
        config = _plain(commission_per_trade=1.0, slippage_pct=0.001)
        trade = run_backtest(df, _signal(df, 1, stop=95.0, target=115.0), config).trades.iloc[0]
        assert trade["entry_price"] == pytest.approx(100.1)
        assert trade["exit_price"] == pytest.approx(95 * 0.999)
        assert trade["commission"] == 2.0
        shares = 1000 / (100.1 - 95)
        assert trade["pnl"] == pytest.approx(shares * (95 * 0.999 - 100.1) - 2.0)
        assert trade["pnl_r"] < -1.0

    def test_reward_risk_filter_uses_actual_fill(self):
        df = _bars([FLAT, FLAT, (103, 104, 102, 103), FLAT, FLAT])
        signals = _signal(df, 1, stop=95.0, target=110.0)   # 2:1 at 100, below 1:1 at 103
        assert run_backtest(df, signals, _plain()).trades.empty
        assert len(run_backtest(df, signals, _plain(min_reward_risk=0.5)).trades) == 1

    def test_invalid_stop_skips_trade(self):
        df = _bars([FLAT] * 5)
        assert run_backtest(df, _signal(df, 1, stop=105.0, target=120.0), _plain()).trades.empty
        assert run_backtest(df, _signal(df, 1, stop=np.nan, target=120.0), _plain()).trades.empty

    def test_three_part_scale_in(self):
        df = _bars([FLAT, FLAT, FLAT,
                    (95, 96, 78, 82),      # trades through 80  -> part 2
                    (82, 83, 62, 70),      # trades through 64  -> part 3
                    (70, 72, 69, 71)])
        config = _plain(entry_parts=3, scale_in_drop_pct=0.20)
        trade = run_backtest(df, _signal(df, 1, stop=50.0, target=200.0), config).trades.iloc[0]
        assert trade["parts_filled"] == 3
        assert trade["entry_price"] == pytest.approx((100 + 80 + 64) / 3)
        assert trade["shares"] == pytest.approx(20)          # $1000 risk / $50, in 3 parts
        assert trade["pnl"] == pytest.approx(20 * (71 - (100 + 80 + 64) / 3))

    def test_scale_in_fills_at_open_on_gap_down(self):
        df = _bars([FLAT, FLAT, FLAT, (75, 76, 70, 72), (72, 73, 71, 72)])
        config = _plain(entry_parts=3)
        trade = run_backtest(df, _signal(df, 1, stop=50.0, target=200.0), config).trades.iloc[0]
        assert trade["parts_filled"] == 2
        assert trade["entry_price"] == pytest.approx((100 + 75) / 2)

    def test_no_scale_in_below_stop(self):
        df = _bars([FLAT, FLAT, FLAT, (100, 100, 84, 86), FLAT])
        config = _plain(entry_parts=3)
        trade = run_backtest(df, _signal(df, 1, stop=85.0, target=140.0), config).trades.iloc[0]
        assert trade["parts_filled"] == 1
        assert trade["shares"] == pytest.approx(1000 / 15 / 3)
        assert trade["pnl_r"] == pytest.approx(-1.0)

    def test_drawdown_halves_size_then_halts(self):
        loss = (100, 100, 79, 80)
        df = _bars([FLAT, FLAT, loss, FLAT, FLAT, loss, FLAT, FLAT, loss, FLAT])
        signals = _signal(df, [1, 4, 7], stop=80.0, target=150.0)
        trades = run_backtest(df, signals, _plain(risk_per_trade=0.12)).trades
        # Trade 1 loses 12% -> trade 2 at half risk (6% of 88k) -> drawdown 17.3%, still trading
        assert len(trades) == 3
        assert trades.iloc[0]["pnl"] == pytest.approx(-12_000)
        assert trades.iloc[1]["pnl"] == pytest.approx(-88_000 * 0.06)

        halted = run_backtest(
            df, signals, _plain(risk_per_trade=0.25, max_position_pct=2.0)).trades
        assert len(halted) == 1    # 25% drawdown after the first loss blocks new entries

    def test_from_yaml_reads_project_config(self):
        config = BacktestConfig.from_yaml()
        assert config.entry_parts == 3
        assert config.scale_in_drop_pct == 0.20
        assert config.risk_per_trade == 0.01
        assert config.max_position_pct == 0.10
        assert config.min_reward_risk == 2.0
        assert (config.dd_half_size, config.dd_halt) == (0.10, 0.20)

    def test_validation(self):
        df = _bars([FLAT] * 5)
        signals = _signal(df, 1, stop=95.0, target=110.0)
        with pytest.raises(ValueError, match="missing price columns"):
            run_backtest(df.drop(columns=["open"]), signals)
        with pytest.raises(ValueError, match="missing signal columns"):
            run_backtest(df, signals.drop(columns=["stop"]))
        with pytest.raises(ValueError, match="index must match"):
            run_backtest(df, signals.iloc[:-1])
        bad = df.copy()
        bad.iloc[2, 0] = np.nan
        with pytest.raises(ValueError, match="NaN"):
            run_backtest(bad, signals)

    def test_backtester_interface(self):
        df = _bars([FLAT, FLAT, FLAT, (100, 115, 99, 112), FLAT])
        entry = pd.Series([0, 1, 0, 0, 0], index=df.index)
        out = Backtester(_plain()).run(df, entry, pd.Series(95.0, index=df.index),
                                      pd.Series(110.0, index=df.index))
        assert out["metrics"]["n_trades"] == 1
        assert out["trades"].iloc[0]["result"] == "target"


# ── Engine: accounting and lookahead on realistic data ───────────────────────

class TestEngineIntegrity:
    @pytest.mark.parametrize("name", list(STRATEGIES))
    def test_equity_change_equals_sum_of_trade_pnl(self, name):
        df = _market()
        result = run_backtest(df, STRATEGIES[name](df), BacktestConfig())
        assert len(result.trades) > 0
        assert result.equity.iloc[-1] - 100_000 == pytest.approx(result.trades["pnl"].sum())

    def test_trades_respect_rules(self):
        df = _market()
        config = BacktestConfig()
        trades = run_backtest(df, STRATEGIES["support_bounce"](df), config).trades
        assert (trades["exit_time"] >= trades["entry_time"]).all()
        assert (trades["entry_time"].iloc[1:].to_numpy() >= trades["exit_time"].iloc[:-1].to_numpy()).all()
        assert (trades["stop"] < trades["entry_price"]).all()
        assert (trades["target"] > trades["entry_price"]).all()
        assert (trades["shares"] * trades["entry_price"] <= 100_000 * 1.2 * config.max_position_pct).all()
        targets = trades[trades["result"] == "target"]
        assert (targets["pnl_r"] >= config.min_reward_risk * 0.9).all()

    def test_entry_fills_at_open_after_signal(self):
        df = _market()
        signals = STRATEGIES["support_bounce"](df)
        config = BacktestConfig(slippage_pct=0.0, entry_parts=1)
        trades = run_backtest(df, signals, config).trades
        for _, trade in trades.iterrows():
            pos = df.index.get_loc(trade["entry_time"])
            assert signals["entry"].iloc[pos - 1]
            assert trade["entry_price"] == pytest.approx(df["open"].iloc[pos])

    def test_future_bars_do_not_change_past_trades(self):
        df = _market()
        signals = STRATEGIES["support_bounce"](df)
        full = run_backtest(df, signals, BacktestConfig())
        cut = 900
        part = run_backtest(df.iloc[:cut], signals.iloc[:cut], BacktestConfig())
        closed = part.trades[part.trades["result"] != "end_of_data"]
        pd.testing.assert_frame_equal(closed, full.trades.iloc[:len(closed)])
        pd.testing.assert_series_equal(part.equity.iloc[:-1], full.equity.iloc[:cut - 1])


# ── Strategies ────────────────────────────────────────────────────────────────

class TestStrategies:
    @pytest.mark.parametrize("name", list(STRATEGIES))
    def test_signal_frame(self, name):
        df = _market()
        signals = STRATEGIES[name](df)
        assert list(signals.columns) == ["entry", "stop", "target", "target_rr"]
        assert signals.index.equals(df.index)
        assert signals["entry"].dtype == bool and signals["entry"].any()
        at_entry = signals[signals["entry"]]
        assert (at_entry["stop"] < df.loc[at_entry.index, "close"]).all()
        assert (at_entry["target"].notna() | at_entry["target_rr"].notna()).all()

    @pytest.mark.parametrize("name", list(STRATEGIES))
    def test_no_lookahead(self, name):
        """The signal row at bar k is the same whether or not later bars exist."""
        df = _market(900, seed=3)
        full = STRATEGIES[name](df)
        entry_bars = np.flatnonzero(full["entry"].to_numpy())
        assert len(entry_bars) > 0
        checkpoints = sorted(set(range(260, 900, 37)) | set(entry_bars[:12] + 1))
        for k in checkpoints:
            partial = STRATEGIES[name](df.iloc[:k])
            pd.testing.assert_series_equal(
                partial.iloc[-1], full.iloc[k - 1], check_names=False, check_dtype=False)

    def test_support_bounce_target_is_resistance(self):
        df = _market()
        signals = STRATEGIES["support_bounce"](df, min_reward_risk=2.0)
        at_entry = signals[signals["entry"]]
        close = df.loc[at_entry.index, "close"]
        assert ((at_entry["target"] - close) / (close - at_entry["stop"]) >= 2.0).all()

    def test_trend_pullback_only_in_uptrend(self):
        from quant.indicators.trend import ema
        df = _market(seed=3)
        signals = STRATEGIES["trend_pullback"](df)
        assert signals["entry"].any()
        assert (df["close"] > ema(df["close"], 200))[signals["entry"]].all()

    def test_order_block_filters_only_remove_entries(self):
        df = _market()
        strict = STRATEGIES["smart_money_ob"](df)["entry"]
        loose = STRATEGIES["smart_money_ob"](df, require_fvg=False, premium_discount=False)["entry"]
        assert loose.sum() > strict.sum() > 0
        assert loose[strict].all()


# ── Walk-forward ──────────────────────────────────────────────────────────────

GRID = {"touch_tol": [0.005, 0.01, 0.02], "atr_buffer": [0.5, 1.0]}


class TestWalkForward:
    def test_window_layout(self):
        bounds = window_bounds(1500, n_windows=5, in_sample_pct=0.70)
        assert len(bounds) == 5
        assert bounds[-1][2] == 1500
        for (start, is_end, oos_end), nxt in zip(bounds, bounds[1:] + [None]):
            assert start < is_end < oos_end
            if nxt is not None:
                assert (is_end - start) / (oos_end - start) == pytest.approx(0.70, abs=0.01)
                assert nxt[1] == oos_end       # next OOS starts where this one ends

    def test_too_little_data_rejected(self):
        with pytest.raises(ValueError, match="not enough data"):
            window_bounds(100, n_windows=5)

    def test_result_structure(self):
        df = _market()
        result = walk_forward(df, STRATEGIES["support_bounce"], GRID)
        assert len(result.windows) == 5
        for w in result.windows:
            assert w.in_sample_start < w.in_sample_end < w.out_sample_start <= w.out_sample_end
            assert w.params["touch_tol"] in GRID["touch_tol"]
            assert w.params["atr_buffer"] in GRID["atr_buffer"]
        first_oos = result.windows[0].out_sample_start
        assert result.oos_equity.index[0] == first_oos
        assert result.oos_equity.index.is_monotonic_increasing
        assert result.oos_equity.index.is_unique
        # OOS equity covers only the walk-forward slice (final 30% held out in final_oos_data)
        n_final = len(result.final_oos_data)
        walk_df = df.iloc[:len(df) - n_final]
        assert len(result.oos_equity) == len(walk_df.loc[first_oos:])
        assert (result.oos_trades["entry_time"] >= first_oos).all()
        assert result.oos_metrics["n_trades"] == len(result.oos_trades)
        assert sum(w.out_sample_metrics["n_trades"] for w in result.windows) == len(result.oos_trades)

    def test_out_of_sample_is_at_least_30_pct(self):
        df = _market()
        result = walk_forward(df, STRATEGIES["support_bounce"], GRID)
        # The final held-out slice (final_oos_data) must be at least 30% of total data
        assert len(result.final_oos_data) / len(df) >= 0.30

    def test_equity_is_chained_across_windows(self):
        df = _market()
        result = walk_forward(df, STRATEGIES["support_bounce"], GRID)
        assert result.oos_equity.iloc[0] == pytest.approx(100_000)
        growth = np.prod([1 + w.out_sample_metrics["total_return"] for w in result.windows])
        assert result.oos_equity.iloc[-1] / 100_000 == pytest.approx(growth, abs=1e-3)

    def test_parameters_chosen_without_seeing_future(self):
        df = _market()
        base = walk_forward(df, STRATEGIES["support_bounce"], GRID)
        cut = df.index.get_loc(base.windows[0].out_sample_start)
        changed = df.copy()
        rng = np.random.default_rng(99)
        scale = 1 + rng.normal(0, 0.05, len(df) - cut).cumsum()
        changed.iloc[cut:, :4] = changed.iloc[cut:, :4].to_numpy() * np.abs(scale)[:, None]
        other = walk_forward(changed, STRATEGIES["support_bounce"], GRID)
        assert other.windows[0].params == base.windows[0].params
        assert other.windows[0].in_sample_metrics == base.windows[0].in_sample_metrics

    def test_best_in_sample_params_are_selected(self):
        df = _market()
        result = walk_forward(df, STRATEGIES["support_bounce"], GRID, min_trades=0)
        start = df.index.get_loc(result.windows[0].in_sample_start)
        end = df.index.get_loc(result.windows[0].in_sample_end) + 1
        scores = []
        for tol in GRID["touch_tol"]:
            for buf in GRID["atr_buffer"]:
                signals = STRATEGIES["support_bounce"](df, touch_tol=tol, atr_buffer=buf)
                run = run_backtest(df.iloc[start:end], signals.iloc[start:end], BacktestConfig())
                scores.append(run.metrics["expectancy_r"])
        assert result.windows[0].in_sample_metrics["expectancy_r"] == max(scores)

    def test_overfit_warning_rule(self):
        df = _market()
        result = walk_forward(df, STRATEGIES["support_bounce"], GRID)
        for w in result.windows:
            assert w.overfit_warning == (w.in_sample_metrics["n_trades"] < 20)

    def test_summary(self):
        summary = walk_forward(_market(), STRATEGIES["support_bounce"], GRID).summary()
        assert summary["windows"] == 5
        assert isinstance(summary["oos_significant"], bool)
        assert isinstance(summary["oos_profitable"], bool)
        for key in ("oos_cagr", "oos_sharpe", "oos_sortino", "oos_max_drawdown",
                    "oos_win_rate", "oos_profit_factor", "oos_expectancy_r"):
            assert key in summary

    def test_no_grid_runs_fixed_parameters(self):
        result = walk_forward(_market(), STRATEGIES["trend_pullback"])
        assert all(w.params == {} for w in result.windows)


# ── Comparison ────────────────────────────────────────────────────────────────

class TestComparison:
    def test_compare_strategies(self):
        df = _market()
        table = compare_strategies(df, {
            "support_bounce": STRATEGIES["support_bounce"],
            "ob_loose": (STRATEGIES["smart_money_ob"], {"require_fvg": False}),
        })
        assert set(table.index) == {"support_bounce", "ob_loose", "buy_and_hold"}
        for col in ("cagr", "sharpe", "sortino", "profit_factor", "win_rate", "max_drawdown"):
            assert col in table.columns
        assert table["sharpe"].is_monotonic_decreasing
        assert table.loc["buy_and_hold", "n_trades"] == 0
        expected = df["close"].iloc[-1] / df["close"].iloc[0] - 1
        assert table.loc["buy_and_hold", "total_return"] == pytest.approx(expected, abs=1e-4)


# ── RC5 Section 4: Calmar, VaR, ES (new metrics) ─────────────────────────────

class TestRC5Metrics:
    """RC5 Section 4 — Calmar Ratio, VaR 95%, ES 95%."""

    def _rising_equity(self, n: int = 500) -> pd.Series:
        idx = pd.date_range("2022-01-01", periods=n, freq="B")
        return pd.Series(100_000 * (1 + 0.0005) ** np.arange(n), index=idx)

    def _volatile_equity(self, n: int = 500, seed: int = 42) -> pd.Series:
        rng = np.random.default_rng(seed)
        idx = pd.date_range("2022-01-01", periods=n, freq="B")
        returns = rng.normal(0.0005, 0.015, n)
        prices = 100_000 * np.cumprod(1 + returns)
        return pd.Series(prices, index=idx)

    # ── Calmar ────────────────────────────────────────────────────────────────

    def test_calmar_positive_for_profitable_equity(self):
        from quant.backtesting.metrics import calmar_ratio
        eq = self._volatile_equity()
        calmar = calmar_ratio(eq)
        assert calmar > 0

    def test_calmar_zero_no_drawdown(self):
        from quant.backtesting.metrics import calmar_ratio
        eq = self._rising_equity()
        # Monotonically rising: drawdown is zero → calmar returns 0.0
        assert calmar_ratio(eq) == 0.0

    def test_calmar_in_compute_metrics(self):
        """compute_metrics() must include calmar key."""
        df = _market()
        result = run_backtest(df, STRATEGIES["support_bounce"](df), BacktestConfig())
        assert "calmar" in result.metrics

    # ── VaR ───────────────────────────────────────────────────────────────────

    def test_var_non_negative(self):
        from quant.backtesting.metrics import value_at_risk
        eq = self._volatile_equity()
        returns = eq.pct_change().dropna()
        var = value_at_risk(returns, confidence=0.95)
        assert var >= 0

    def test_var_increases_with_confidence(self):
        from quant.backtesting.metrics import value_at_risk
        eq = self._volatile_equity()
        returns = eq.pct_change().dropna()
        var_90 = value_at_risk(returns, confidence=0.90)
        var_95 = value_at_risk(returns, confidence=0.95)
        var_99 = value_at_risk(returns, confidence=0.99)
        assert var_90 <= var_95 <= var_99

    def test_var_in_compute_metrics(self):
        df = _market()
        result = run_backtest(df, STRATEGIES["support_bounce"](df), BacktestConfig())
        assert "var_95" in result.metrics
        assert result.metrics["var_95"] >= 0

    # ── ES ────────────────────────────────────────────────────────────────────

    def test_es_non_negative(self):
        from quant.backtesting.metrics import expected_shortfall
        eq = self._volatile_equity()
        returns = eq.pct_change().dropna()
        es = expected_shortfall(returns, confidence=0.95)
        assert es >= 0

    def test_es_geq_var(self):
        """ES must be >= VaR at the same confidence level (ES = tail average)."""
        from quant.backtesting.metrics import value_at_risk, expected_shortfall
        eq = self._volatile_equity()
        returns = eq.pct_change().dropna()
        var = value_at_risk(returns, confidence=0.95)
        es  = expected_shortfall(returns, confidence=0.95)
        assert es >= var - 1e-9

    def test_es_in_compute_metrics(self):
        df = _market()
        result = run_backtest(df, STRATEGIES["support_bounce"](df), BacktestConfig())
        assert "es_95" in result.metrics
        assert result.metrics["es_95"] >= 0
