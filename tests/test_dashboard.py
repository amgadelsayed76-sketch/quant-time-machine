"""Phase 8 tests — local data sources, scanner, charts and the Streamlit app."""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from quant.backtesting import STRATEGIES, BacktestConfig, run_backtest, walk_forward
from quant.data.local import (
    DEMO_SYMBOLS, demo_ohlcv, load_ohlcv_csv, resample_ohlcv, validate_ohlcv,
)
from quant.indicators.engine import TechnicalAnalysisEngine
from quant.models.simulation import SimConfig
from quant.portfolio import PortfolioTracker, group_exposure
from quant.scanner import COLUMNS, scan, scan_symbol
from quant.simulation import MonteCarloEngine
from quant.smart_money.engine import SmartMoneyEngine
from quant.viz import charts

APP = str(Path(__file__).parent.parent / "dashboard" / "app.py")


# ── Local data ────────────────────────────────────────────────────────────────

class TestLocalData:
    def test_demo_is_deterministic_and_valid(self):
        a, b = demo_ohlcv("DEMO-A"), demo_ohlcv("DEMO-A")
        pd.testing.assert_frame_equal(a, b)
        assert not a["close"].equals(demo_ohlcv("DEMO-B")["close"])
        assert len(a) == 750 and a.index.is_monotonic_increasing
        validate_ohlcv(a)

    def test_demo_symbols_are_labelled_as_demo(self):
        assert all(s.startswith("DEMO") for s in DEMO_SYMBOLS)

    def test_csv_round_trip(self):
        df = demo_ohlcv("DEMO-A", 100)
        text = df.rename(columns=str.title).rename_axis("Date").to_csv()
        loaded = load_ohlcv_csv(io.StringIO(text))
        pd.testing.assert_frame_equal(loaded, df, check_freq=False, check_names=False)

    def test_csv_is_sorted(self):
        df = demo_ohlcv("DEMO-A", 50)
        loaded = load_ohlcv_csv(io.StringIO(df.iloc[::-1].to_csv()))
        assert loaded.index.is_monotonic_increasing

    @pytest.mark.parametrize("breakage,message", [
        (lambda d: d.drop(columns=["volume"]), "missing columns"),
        (lambda d: d.assign(close=np.nan), "NaN"),
        (lambda d: d.assign(high=d["low"] - 1), "violate"),
        (lambda d: d.assign(volume=-1.0), "violate"),
        (lambda d: d.assign(close="abc"), "NaN"),
    ])
    def test_csv_rejects_bad_data(self, breakage, message):
        bad = breakage(demo_ohlcv("DEMO-A", 30))
        with pytest.raises(ValueError, match=message):
            load_ohlcv_csv(io.StringIO(bad.to_csv()))

    def test_csv_needs_time_column(self):
        with pytest.raises(ValueError, match="no time column"):
            load_ohlcv_csv(io.StringIO("open,high,low,close,volume\n1,2,0.5,1.5,10\n"))

    def test_csv_rejects_duplicate_dates(self):
        df = demo_ohlcv("DEMO-A", 10)
        with pytest.raises(ValueError, match="duplicate"):
            load_ohlcv_csv(io.StringIO(pd.concat([df, df.iloc[[0]]]).to_csv()))

    def test_resample_weekly(self):
        daily = demo_ohlcv("DEMO-A", 100)
        weekly = resample_ohlcv(daily, "1w")
        assert len(weekly) < len(daily) / 4
        week = daily.loc[weekly.index[1] - pd.Timedelta(days=6): weekly.index[1]]
        row = weekly.iloc[1]
        assert row["open"] == week["open"].iloc[0] and row["close"] == week["close"].iloc[-1]
        assert row["high"] == week["high"].max() and row["low"] == week["low"].min()
        assert row["volume"] == week["volume"].sum()
        assert weekly["volume"].sum() == daily["volume"].sum()
        validate_ohlcv(weekly)

    def test_resample_passthrough_and_errors(self):
        daily = demo_ohlcv("DEMO-A", 60)
        assert resample_ohlcv(daily, "1d") is daily
        assert len(resample_ohlcv(daily, "1mo")) in (3, 4)
        with pytest.raises(ValueError, match="cannot resample"):
            resample_ohlcv(daily, "4h")


# ── Yahoo history (parsing only — no network in tests) ───────────────────────

def _chart_payload(rows, tz="America/New_York"):
    """rows: list of (iso_time_utc, o, h, l, c, v)."""
    stamps = [int(pd.Timestamp(r[0], tz="UTC").timestamp()) for r in rows]
    cols = list(zip(*[r[1:] for r in rows]))
    quote = dict(zip(["open", "high", "low", "close", "volume"], [list(c) for c in cols]))
    return {"chart": {"error": None, "result": [{
        "meta": {"exchangeTimezoneName": tz}, "timestamp": stamps,
        "indicators": {"quote": [quote]}}]}}


class TestYahoo:
    ROWS = [
        ("2026-11-11 14:30", 10.0, 11.0, 9.5, 10.5, 1000),
        ("2026-11-12 14:30", None, None, None, None, None),      # Yahoo null bar
        ("2026-11-13 14:30", 10.5, 12.0, 10.4, 11.8, 1500),
    ]

    def test_parse_drops_null_bars_without_filling(self):
        from quant.data.yahoo import parse_chart
        df = parse_chart(_chart_payload(self.ROWS), "X")
        assert list(df.index) == [pd.Timestamp("2026-11-11"), pd.Timestamp("2026-11-13")]
        assert df.loc["2026-11-13"].tolist() == [10.5, 12.0, 10.4, 11.8, 1500.0]
        assert df.index.tz is None

    def test_parse_uses_exchange_date(self):
        from quant.data.yahoo import parse_chart
        rows = [("2026-11-12 20:00", 1.0, 2.0, 0.5, 1.5, 10)]    # 00:00 on the 13th in Dubai
        df = parse_chart(_chart_payload(rows, tz="Asia/Dubai"), "X")
        assert df.index[0] == pd.Timestamp("2026-11-13")

    def test_parse_errors(self):
        from quant.data.yahoo import parse_chart
        with pytest.raises(ValueError, match="No data found"):
            parse_chart({"chart": {"error": {"description": "No data found"}}}, "X")
        with pytest.raises(ValueError, match="no price history"):
            parse_chart({"chart": {"error": None, "result": []}}, "X")
        bad = [("2026-11-13 14:30", 10.0, 9.0, 9.5, 10.5, 100)]  # high below open
        with pytest.raises(ValueError, match="violate"):
            parse_chart(_chart_payload(bad), "X")

    def test_download_skips_failures(self, tmp_path, monkeypatch):
        from quant.data import yahoo

        def fake_fetch(symbol, years):
            if symbol == "BAD":
                raise ConnectionError("BAD: Yahoo request failed")
            return demo_ohlcv("DEMO-A", 40)

        monkeypatch.setattr(yahoo, "fetch_daily", fake_fetch)
        monkeypatch.setattr(yahoo, "PAUSE_SECONDS", 0)
        written = yahoo.download(["good", "BAD"], out_dir=tmp_path)
        assert list(written) == ["GOOD"]
        assert [p.name for p in tmp_path.iterdir()] == ["GOOD.csv"]
        pd.testing.assert_frame_equal(load_ohlcv_csv(written["GOOD"]), demo_ohlcv("DEMO-A", 40),
                                      check_freq=False)


# ── Scanner ───────────────────────────────────────────────────────────────────

class TestScanner:
    def test_scan_table(self):
        frames = {s: demo_ohlcv(s) for s in DEMO_SYMBOLS[:3]}
        table = scan(frames)
        assert list(table.columns) == COLUMNS
        assert set(table["symbol"]) == set(frames)
        assert table["rsi14"].between(0, 100).all()
        assert set(table["structure"]) <= {"bullish", "bearish", "unknown"}
        assert set(table["zone"]) <= {"premium", "discount", "equilibrium"}

    def test_row_matches_engines(self):
        df = demo_ohlcv("DEMO-C")
        row = scan_symbol("DEMO-C", df)
        assert row["close"] == pytest.approx(df["close"].iloc[-1])
        assert row["change_pct"] == pytest.approx(
            (df["close"].iloc[-1] / df["close"].iloc[-2] - 1) * 100)
        fired = [n for n, fn in STRATEGIES.items() if fn(df)["entry"].iloc[-1]]
        assert row["signals"] == ", ".join(fired)

    def test_signal_reported_on_the_bar_it_fires(self):
        df = demo_ohlcv("DEMO-A")
        entries = np.flatnonzero(STRATEGIES["support_bounce"](df)["entry"].to_numpy())
        assert len(entries) > 0
        cut = df.iloc[:entries[-1] + 1]
        row = scan_symbol("DEMO-A", cut)
        assert "support_bounce" in row["signals"]
        assert row["stop"] < row["close"]
        assert "support_bounce" not in scan_symbol("DEMO-A", cut.iloc[:-1])["signals"]

    def test_short_history_is_flagged_not_dropped(self):
        table = scan({"OK": demo_ohlcv("DEMO-A"), "SHORT": demo_ohlcv("DEMO-B", 20)})
        short = table[table["symbol"] == "SHORT"].iloc[0]
        assert "needs 60 bars" in short["note"]
        assert pd.isna(short["close"])

    def test_signals_sorted_first(self):
        df = demo_ohlcv("DEMO-A")
        last_entry = np.flatnonzero(STRATEGIES["support_bounce"](df)["entry"].to_numpy())[-1]
        table = scan({"QUIET": df.iloc[:last_entry], "FIRED": df.iloc[:last_entry + 1]})
        assert table.iloc[0]["symbol"] == "FIRED"


# ── Charts ────────────────────────────────────────────────────────────────────

def _trace_names(fig: go.Figure) -> list[str]:
    return [t.name for t in fig.data]


class TestCharts:
    df = demo_ohlcv("DEMO-A")

    def test_price_chart(self):
        fig = charts.price_chart(TechnicalAnalysisEngine().compute(self.df), "x")
        names = _trace_names(fig)
        assert isinstance(fig.data[0], go.Candlestick)
        for expected in ("EMA20", "EMA50", "EMA200", "Bollinger", "Volume", "RSI"):
            assert expected in names
        assert len(fig.data[0].x) == 300

    def test_price_chart_without_indicators(self):
        fig = charts.price_chart(self.df)
        assert _trace_names(fig) == ["Price", "Volume"]

    def test_smart_money_chart_draws_every_zone(self):
        result = SmartMoneyEngine().compute(self.df)
        fig = charts.smart_money_chart(result, "x")
        rects = [s for s in fig.layout.shapes if s.type == "rect"]
        lines = [s for s in fig.layout.shapes if s.type == "line"]
        assert len(rects) == len(result.order_blocks) + len(result.fvgs)
        assert len(lines) == len(result.liquidity_pools)
        assert len(rects) > 0
        assert all(s.y1 >= s.y0 for s in rects)
        assert all(s.x0 >= fig.data[0].x[0] for s in rects)
        assert any("BOS" in (n or "") for n in _trace_names(fig))

    def test_monte_carlo_charts(self):
        config = SimConfig(symbol="DEMO-A", entry_price=100, stop_price=95,
                           target_price=110, n_periods=30, seed=1)
        result = MonteCarloEngine().run_from_prices(self.df["close"], config)
        fan = charts.monte_carlo_fan(result)
        assert _trace_names(fan) == ["95th percentile", "5th percentile", "Median"]
        assert len(fan.data[2].y) == 31
        levels = sorted(s.y0 for s in fan.layout.shapes)
        assert levels == pytest.approx([0.95, 1.10])
        bars = charts.outcome_chart(result)
        assert sum(bars.data[0].y) == pytest.approx(1.0)

    def test_backtest_charts(self):
        result = run_backtest(self.df, STRATEGIES["support_bounce"](self.df), BacktestConfig())
        hold = 100_000 * self.df["close"] / self.df["close"].iloc[0]
        fig = charts.equity_chart({"strategy": result.equity, "Buy & hold": hold})
        assert _trace_names(fig) == ["strategy", "Buy & hold", "Drawdown"]
        assert max(fig.data[2].y) <= 0
        hist = charts.r_distribution(result.trades)
        assert len(hist.data[0].x) + len(hist.data[1].x) == len(result.trades)

    def test_walk_forward_chart(self):
        wf = walk_forward(self.df, STRATEGIES["support_bounce"], {"touch_tol": [0.01, 0.02]})
        fig = charts.walk_forward_chart(wf)
        assert len(fig.data[0].y) == len(wf.oos_equity)
        assert len(fig.layout.shapes) == 5

    def test_exposure_chart_includes_cash(self):
        from tests.test_portfolio import SECTORS, _tracker
        tracker = _tracker()
        fig = charts.exposure_chart(group_exposure(tracker, "sector", SECTORS),
                                    tracker.cash, "x")
        assert "Cash" in fig.data[0].labels
        assert sum(fig.data[0].values) == pytest.approx(tracker.equity)


# ── Streamlit app (headless) ──────────────────────────────────────────────────

def _app(page: str | None = None):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=120).run()
    if page:
        at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _button(at, label: str):
    return next(b for b in at.button if label in b.label)


class TestApp:
    def test_scanner_page(self):
        at = _app()
        assert at.title[0].value == "Stock Scanner"
        assert "Synthetic demo data" in at.warning[0].value
        assert len(at.dataframe[0].value) == len(DEMO_SYMBOLS)

    def test_demo_warning_on_every_data_page(self):
        for page in ("Smart Money Map", "Simulation", "Strategy Lab"):
            assert any("Synthetic demo data" in w.value for w in _app(page).warning), page

    def test_smart_money_page(self):
        at = _app("Smart Money Map")
        assert [m.label for m in at.metric][:2] == ["Structure", "Zone"]
        assert len(at.tabs) == 3

    def test_simulation_page_runs(self):
        at = _app("Simulation")
        assert not at.metric
        _button(at, "Run 10,000 simulations").click().run()
        assert not at.exception
        values = {m.label: m.value for m in at.metric}
        assert values["Reward : risk"] == "2.00"
        total = float(values["Target first"].rstrip("%")) + float(values["Stop first"].rstrip("%"))
        assert 0 < total <= 100.01
        # fixed Time Machine rules are visible on the page: intervals, seed, costs, conservative mode
        captions = " ".join(c.value for c in at.caption)
        assert "Monte Carlo 95% interval" in captions and "history resampled" in captions
        assert "seed" in captions and "costs 0.10%" in captions and "stop first" in captions
        assert not any("Close-only" in w.value for w in at.warning)

    def test_simulation_costs_are_adjustable_but_never_hidden(self):
        at = _app("Simulation")
        for n in at.number_input:
            if n.label.startswith(("Commission", "Slippage")):
                n.set_value(0.0)
        _button(at, "Run 10,000 simulations").click().run()
        assert any("mandatory" in e.value for e in at.error)       # zero costs refused
        assert not at.metric

    def test_non_bootstrap_method_warns_that_wicks_are_not_modelled(self):
        at = _app("Simulation")
        next(s for s in at.selectbox if s.label == "Method").set_value("parametric")
        _button(at, "Run 10,000 simulations").click().run()
        assert not at.exception
        assert any("Close-only simulation" in w.value for w in at.warning)

    def test_simulation_rejects_bad_levels(self):
        at = _app("Simulation")
        stop = next(n for n in at.number_input if n.label.startswith("Stop"))
        stop.set_value(10_000.0)
        _button(at, "Run 10,000 simulations").click().run()
        assert not at.exception
        assert any("opposite sides" in e.value for e in at.error)
        assert not at.metric

    def test_strategy_lab_page(self):
        at = _app("Strategy Lab")
        labels = [m.label for m in at.metric]
        for expected in ("CAGR", "Sharpe", "Sortino", "Max drawdown", "Win rate",
                         "Profit factor", "Trades"):
            assert expected in labels

    def test_walk_forward_runs(self):
        at = _app("Strategy Lab")
        _button(at, "Run walk-forward").click().run()
        assert not at.exception
        assert "OOS expectancy" in [m.label for m in at.metric]

    def test_weekly_timeframe(self):
        at = _app()
        next(s for s in at.sidebar.selectbox if s.label == "Timeframe").set_value("1w").run()
        assert not at.exception
        assert "bars" in at.sidebar.caption[0].value

    def test_csv_source_prompts_for_upload(self):
        at = _app()
        at.sidebar.selectbox[0].set_value("CSV upload").run()
        assert not at.exception
        assert any("Upload" in i.value for i in at.info)

    def test_saved_files_source(self, tmp_path, monkeypatch):
        from quant.config import clear_cache
        demo_ohlcv("DEMO-A", 300).to_csv(tmp_path / "abc.csv")
        (tmp_path / "broken.csv").write_text("date,open\n2026-01-01,1\n", encoding="utf-8")
        monkeypatch.setenv("RAW_DATA_DIR", str(tmp_path))
        clear_cache()
        try:
            at = _app()
            at.sidebar.selectbox[0].set_value("Saved files (data/raw)").run()
            assert not at.exception
            assert not any("Synthetic demo data" in w.value for w in at.warning)
            symbol = next(s for s in at.sidebar.selectbox if s.label == "Symbol")
            assert list(symbol.options) == ["ABC"]
            assert any("broken.csv" in e.value for e in at.sidebar.error)
            assert list(at.dataframe[0].value["symbol"]) == ["ABC"]
        finally:
            clear_cache()

    def test_live_source_without_symbols(self):
        at = _app()
        at.sidebar.selectbox[0].set_value("Live API").run()
        assert not at.exception
        assert any("API keys" in i.value for i in at.info)

    def test_portfolio_page(self):
        at = _app("Portfolio")
        assert any("Add your positions" in i.value for i in at.info)
        at.toggle[0].set_value(True).run()
        assert not at.exception
        values = {m.label: m.value for m in at.metric}
        invested = 40 * 78 + 120 * 46 + 9000 * 3.45 / 3.6725
        assert values["Invested"] == f"${invested:,.0f}"
        assert values["Equity"] == f"${invested + 10_000:,.0f}"
        messages = [w.value for w in at.warning] + [i.value for i in at.info]
        assert any("EXAMPLE-2" in m and "stop" in m for m in messages)       # stop near
        assert any("EXAMPLE-3" in m and "target" in m for m in messages)     # target near
        assert any("EXAMPLE-1" in m and "part 2" in m for m in messages)     # scale-in level

    def test_weekly_review_page(self, tmp_path, monkeypatch):
        import quant.config as config
        monkeypatch.setattr(config, "project_root", lambda: tmp_path)
        at = _app("Weekly Review")
        assert at.title[0].value == "Weekly Review"
        assert any("No review has run yet" in i.value for i in at.info)

        reports = tmp_path / "reports" / "weekly"
        reports.mkdir(parents=True)
        for date, avg_r in (("2026-11-07", 0.1), ("2026-11-14", -0.2)):
            (reports / f"{date}.json").write_text(json.dumps({
                "date": date, "integrity": {"no_lookahead": date == "2026-11-07"},
                "walk_forward_pooled": {"s": {"avg_r": avg_r}},
                "monte_carlo": {"calib_gap_target": 0.05}}), encoding="utf-8")
            (reports / f"{date}.md").write_text(f"# report {date}", encoding="utf-8")
        at = _app("Weekly Review")
        assert any("no_lookahead" in e.value for e in at.error)          # latest has a failed check
        assert at.dataframe[0].value["s Avg R"].tolist() == [0.1, -0.2]  # trend across both reports
        assert at.selectbox[-1].value == "2026-11-14"
        assert any("report 2026-11-14" in m.value for m in at.markdown)

    def test_no_order_functionality_in_app(self):
        source = Path(APP).read_text(encoding="utf-8").lower()
        for forbidden in ("submit_order", "place_order", "create_order", "tradingclient"):
            assert forbidden not in source
