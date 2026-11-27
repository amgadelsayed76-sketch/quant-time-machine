"""Quant Time Machine — Streamlit dashboard.

Run:  streamlit run dashboard/app.py

Research only. Nothing in this app places, changes or cancels an order.
"""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

from quant.backtesting import (
    STRATEGIES, BacktestConfig, compare_strategies, run_backtest, walk_forward,
)
from quant.config import get_settings
from quant.data.local import (
    DEMO_SYMBOLS, demo_ohlcv, load_ohlcv_csv, resample_ohlcv, validate_ohlcv,
)
from quant.indicators.engine import TechnicalAnalysisEngine
from quant.models.bar import Timeframe
from quant.models.simulation import SimConfig
from quant.portfolio import PortfolioMonitor, PortfolioTracker
from quant.portfolio.tracker import CSV_COLUMNS
from quant.risk import RiskEngine, RiskLimits
from quant.scanner import scan
from quant.simulation import MonteCarloEngine
from quant.smart_money.engine import SmartMoneyEngine
from quant.viz import charts

PAGES = ["Scanner", "Smart Money Map", "Simulation", "Strategy Lab", "Portfolio", "Weekly Review"]
SOURCES = ["Demo (synthetic)", "Saved files (data/raw)", "CSV upload", "Live API"]
PARAM_GRIDS = {
    "trend_pullback": {"rsi_max": [40, 50], "atr_mult": [1.5, 2.0, 3.0]},
    "support_bounce": {"touch_tol": [0.005, 0.01, 0.02], "atr_buffer": [0.5, 1.0]},
    "smart_money_ob": {"reward_risk": [2.0, 2.5, 3.0], "require_fvg": [True, False]},
}
EXAMPLE_PORTFOLIO = pd.DataFrame([
    ["EXAMPLE-1", "Technology", "US", "USD", 1, 100.0, 40.0, 60.0, 150.0, 78.0],
    ["EXAMPLE-2", "Technology", "US", "USD", 1, 50.0, 120.0, 45.0, 65.0, 46.0],
    ["EXAMPLE-3", "Energy", "UAE", "AED", 1, 2.50, 9000.0, 2.00, 3.50, 3.45],
], columns=["symbol", "sector", "market", "currency", "part", "entry_price",
            "shares", "stop_price", "target_price", "current_price"])

st.set_page_config(page_title="Quant Time Machine", page_icon="⏱", layout="wide")


# ── Data loading ──────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def _demo(symbol: str, timeframe: str) -> pd.DataFrame:
    return resample_ohlcv(demo_ohlcv(symbol), timeframe)


@st.cache_data(show_spinner=False)
def _saved(path: str, modified: float, timeframe: str) -> pd.DataFrame:
    """`modified` is only part of the cache key, so a re-downloaded file is re-read."""
    return resample_ohlcv(load_ohlcv_csv(path), timeframe)


@st.cache_data(show_spinner="Fetching market data…", ttl=3600)
def _live(symbol: str, timeframe: str, start: str, end: str) -> pd.DataFrame:
    from quant.data.registry import get_registry
    df = get_registry().fetch_df(symbol, Timeframe(timeframe), start, end)
    return validate_ohlcv(df[["open", "high", "low", "close", "volume"]])


def load_frames() -> dict[str, pd.DataFrame]:
    """Sidebar controls for the data source; returns {symbol: OHLCV frame}."""
    source = st.sidebar.selectbox("Data source", SOURCES)
    frames: dict[str, pd.DataFrame] = {}

    if source == "Demo (synthetic)":
        timeframe = st.sidebar.selectbox("Timeframe", ["1d", "1w", "1mo"])
        frames = {s: _demo(s, timeframe) for s in DEMO_SYMBOLS}
        st.warning(
            "**Synthetic demo data.** These prices are randomly generated so you can try "
            "the platform — they are not real market data and nothing here says anything "
            "about a real stock. Switch the data source in the sidebar to use real prices.",
            icon="⚠️",
        )

    elif source == "Saved files (data/raw)":
        timeframe = st.sidebar.selectbox("Timeframe", ["1d", "1w", "1mo"])
        for path in sorted(Path(get_settings().raw_data_dir).glob("*.csv")):
            try:
                frames[path.stem.upper()] = _saved(str(path), path.stat().st_mtime, timeframe)
            except ValueError as exc:
                st.sidebar.error(f"{path.name}: {exc}")
        if not frames:
            st.info("No CSV files in `data/raw` yet. Download daily history with "
                    "`python -m quant.data.yahoo NVDA INTC --years 5`.")

    elif source == "CSV upload":
        timeframe = st.sidebar.selectbox("Timeframe", ["1d", "1w", "1mo"],
                                         help="Weekly and monthly are resampled from daily files.")
        files = st.sidebar.file_uploader(
            "OHLCV files (one per symbol)", type="csv", accept_multiple_files=True,
            help="Columns: date, open, high, low, close, volume. The file name is the symbol.")
        for f in files or []:
            symbol = Path(f.name).stem.upper()
            try:
                frames[symbol] = resample_ohlcv(load_ohlcv_csv(f), timeframe)
            except ValueError as exc:
                st.sidebar.error(f"{f.name}: {exc}")
        if not frames:
            st.info("Upload one or more OHLCV CSV files in the sidebar to begin.")

    else:
        timeframe = st.sidebar.selectbox("Timeframe", [t.value for t in Timeframe], index=5)
        raw = st.sidebar.text_input("Symbols (comma separated)", "")
        years = st.sidebar.slider("History (years)", 1, 10, 3)
        end = date.today()
        start = end - timedelta(days=365 * years)
        for symbol in [s.strip().upper() for s in raw.split(",") if s.strip()]:
            try:
                frames[symbol] = _live(symbol, timeframe, start.isoformat(), end.isoformat())
            except Exception as exc:  # provider errors vary; show them, never substitute data
                st.sidebar.error(f"{symbol}: {exc}")
        if not frames:
            st.info("Enter symbols in the sidebar. Live data needs API keys in `.env` "
                    "(see `.env.example`); UAE symbols need the ADX connector.")

    st.session_state["timeframe"] = timeframe
    return frames


def pick_symbol(frames: dict[str, pd.DataFrame]) -> tuple[str, pd.DataFrame]:
    symbol = st.sidebar.selectbox("Symbol", list(frames))
    df = frames[symbol]
    st.sidebar.caption(f"{len(df):,} bars · {df.index[0]:%Y-%m-%d} → {df.index[-1]:%Y-%m-%d}")
    return symbol, df


def metric_row(items: list[tuple[str, str]]) -> None:
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.metric(label, value)


# ── Pages ─────────────────────────────────────────────────────────────────────

def page_scanner(frames: dict[str, pd.DataFrame], symbol: str, df: pd.DataFrame) -> None:
    st.title("Stock Scanner")
    table = scan(frames)
    st.caption("A strategy listed under *signals* fired on the latest bar; "
               "an entry would be at the next bar's open.")
    st.dataframe(
        table, width="stretch", hide_index=True,
        column_config={
            "close": st.column_config.NumberColumn(format="%.2f"),
            "change_pct": st.column_config.NumberColumn("change %", format="%.2f"),
            "rsi14": st.column_config.NumberColumn("RSI 14", format="%.1f"),
            "atr_pct": st.column_config.NumberColumn("ATR %", format="%.2f"),
            "above_ema200": st.column_config.CheckboxColumn("> EMA 200"),
            "bullish_obs": "bull OBs",
            "open_fvgs": "open FVGs",
            "stop": st.column_config.NumberColumn(format="%.2f"),
        },
    )
    st.plotly_chart(
        charts.price_chart(TechnicalAnalysisEngine().compute(df), f"{symbol} — technical view"),
        width="stretch")


def page_smart_money(symbol: str, df: pd.DataFrame) -> None:
    st.title("Smart Money Map")
    left, right = st.columns(2)
    lookback = left.slider("Swing lookback (bars each side)", 2, 10, 5)
    max_bars = right.slider("Bars shown", 100, 500, 250, step=50)
    try:
        result = SmartMoneyEngine(lookback=lookback).compute(df)
    except ValueError as exc:
        st.error(str(exc))
        return

    summary = result.summary()
    metric_row([
        ("Structure", summary["trend"].title()),
        ("Zone", summary["zone"].title()),
        ("Open order blocks", str(summary["order_blocks"])),
        ("Open FVGs", str(summary["fvgs"])),
        ("Liquidity pools", str(summary["liquidity_pools"])),
    ])
    st.plotly_chart(charts.smart_money_chart(result, symbol, max_bars), width="stretch")
    st.caption("Zones are drawn as of the latest bar. A swing is only confirmed "
               f"{lookback} bars after it forms, so the newest structure lags by that much.")

    tab_ob, tab_fvg, tab_liq = st.tabs(["Order blocks", "Fair value gaps", "Liquidity"])
    with tab_ob:
        st.dataframe(pd.DataFrame([{
            "formed": b.bar_time, "direction": b.direction, "top": b.top,
            "bottom": b.bottom, "strength": b.strength,
        } for b in result.order_blocks]), width="stretch", hide_index=True)
    with tab_fvg:
        st.dataframe(pd.DataFrame([{
            "formed": g.bar_time, "direction": g.direction, "top": g.top,
            "bottom": g.bottom, "filled": g.filled_pct,
        } for g in result.fvgs]), width="stretch", hide_index=True)
    with tab_liq:
        st.dataframe(pd.DataFrame([{
            "price": p.price, "side": p.direction, "touches": p.strength,
        } for p in result.liquidity_pools]), width="stretch", hide_index=True)


def page_simulation(symbol: str, df: pd.DataFrame) -> None:
    st.title("Monte Carlo Simulation")
    last = float(df["close"].iloc[-1])
    atr = float(TechnicalAnalysisEngine().compute_minimal(df)["atr14"].iloc[-1])
    if pd.isna(atr):
        st.error("Not enough history to simulate this symbol.")
        return
    st.caption(f"Last close {last:,.2f} · ATR(14) {atr:,.2f}. "
               "Defaults: stop 2 ATR below, target 4 ATR above.")

    with st.form(f"sim-{symbol}"):
        c1, c2, c3 = st.columns(3)
        entry = c1.number_input("Entry", value=round(last, 2), min_value=0.01)
        stop = c2.number_input("Stop (reference level, not an order)",
                               value=round(last - 2 * atr, 2), min_value=0.01)
        target = c3.number_input("Target", value=round(last + 4 * atr, 2), min_value=0.01)
        c4, c5, c6, c7 = st.columns(4)
        n_periods = c4.number_input("Horizon (bars)", 5, 500, 60)
        method = c5.selectbox("Method", ["bootstrap", "regime", "parametric"],
                              help="Only bootstrap models wicks (conservative stop-first). "
                                   "The others use closes only.")
        regime = c6.selectbox("Regime", ["auto", "bull", "bear", "sideways"],
                              help="Only used by the regime method. "
                                   "Auto starts in the current regime and lets it switch.")
        seed = c7.number_input("Seed (0 = random, saved either way)", 0, 2**31 - 1, 0)
        c8, c9 = st.columns(2)
        commission = c8.number_input("Commission % per side", 0.0, 2.0, 0.10, step=0.05) / 100
        slippage_pct = c9.number_input("Slippage % per side", 0.0, 2.0, 0.10, step=0.05) / 100
        submitted = st.form_submit_button("Run 10,000 simulations", type="primary")

    if submitted:
        try:
            config = SimConfig(
                symbol=symbol, entry_price=entry, stop_price=stop, target_price=target,
                n_periods=int(n_periods), method=method, seed=int(seed) or None,
                timeframe=st.session_state["timeframe"],
                regime=None if regime == "auto" else regime,
                transaction_cost_pct=commission, slippage_pct=slippage_pct,
            )
            with st.spinner("Simulating…"):
                engine = MonteCarloEngine()
                as_of = df.index[-1]                    # only bars closed by now feed the model
                result = (engine.run_from_ohlc(df, config, as_of=as_of) if method == "bootstrap"
                          else engine.run_from_prices(df["close"], config, as_of=as_of))
            st.session_state["sim"] = (symbol, result)
        except ValueError as exc:
            st.session_state.pop("sim", None)
            st.error(str(exc))

    stored = st.session_state.get("sim")
    if not stored or stored[0] != symbol:
        return
    result = stored[1]
    if result.intrabar_mode == "close_only":
        st.warning("Close-only simulation: wicks through the stop or target are NOT modelled, so "
                   "touches are under-counted and this is not conservative. Use the bootstrap "
                   "method for the conservative OHLC model.")
    metric_row([
        ("Target first", f"{result.prob_target_first:.1%}"),
        ("Stop first", f"{result.prob_stop_first:.1%}"),
        ("Expected R (after costs)", f"{result.expected_r:+.2f}"),
        ("Reward : risk", f"{result.config.reward_risk:.2f}"),
        ("Median drawdown", f"{result.median_max_drawdown:.1%}"),
    ])
    summary = result.summary()
    st.caption(
        f"Target first: Monte Carlo 95% interval {summary['target_first_ci95_mc']}; "
        f"with the limited history resampled (5th–95th) {summary['target_first_history_p5_p95']}. "
        f"Stop first: {summary['stop_first_ci95_mc']}.")
    left, right = st.columns([2, 1])
    left.plotly_chart(charts.monte_carlo_fan(result), width="stretch")
    right.plotly_chart(charts.outcome_chart(result), width="stretch")
    cfg = result.config
    st.caption(
        f"Result range (5th–95th percentile): {result.ci_p5:+.2f}R to {result.ci_p95:+.2f}R · "
        f"worst-case drawdown (95th): {result.p95_max_drawdown:.1%} · seed {result.seed_used} (saved to "
        f"reports/simulations/runs.jsonl) · data up to {result.data_as_of} ({result.bars_used} bars) · "
        f"costs {cfg.transaction_cost_pct:.2%} + slippage {cfg.slippage_pct:.2%} per side · "
        f"model: {result.intrabar_mode.replace('_', ' ')} (both touched in one bar = stop first).")


def page_strategy_lab(symbol: str, df: pd.DataFrame) -> None:
    st.title("Strategy Laboratory")
    c1, c2, c3, c4 = st.columns(4)
    name = c1.selectbox("Strategy", list(STRATEGIES))
    capital = c2.number_input("Starting capital", 1_000, 100_000_000, 100_000, step=10_000)
    parts = c3.selectbox("Entry parts", [3, 1], help="3 = three-part entry rule.")
    slippage = c4.number_input("Slippage %", 0.0, 2.0, 0.10, step=0.05) / 100
    config = BacktestConfig.from_yaml(initial_capital=float(capital), entry_parts=parts,
                                      slippage_pct=slippage)
    strategy = STRATEGIES[name]
    st.caption(strategy.__doc__.split("\n\n")[0].replace("\n", " ").strip())

    tab_bt, tab_wf, tab_cmp = st.tabs(["Backtest", "Walk-forward", "Compare strategies"])

    with tab_bt:
        result = run_backtest(df, strategy(df), config)
        m = result.metrics
        metric_row([
            ("CAGR", f"{m['cagr']:.1%}"), ("Sharpe", f"{m['sharpe']:.2f}"),
            ("Sortino", f"{m['sortino']:.2f}"), ("Max drawdown", f"{m['max_drawdown']:.1%}"),
            ("Win rate", f"{m['win_rate']:.0%}"), ("Profit factor", f"{m['profit_factor']:.2f}"),
            ("Trades", str(m["n_trades"])),
        ])
        if not m["significant"]:
            st.warning(f"Only {m['n_trades']} trades — fewer than the 30 needed for the "
                       "result to be statistically meaningful.")
        hold = config.initial_capital * df["close"] / df["close"].iloc[0]
        st.plotly_chart(charts.equity_chart(
            {name: result.equity, "Buy & hold": hold}, f"{symbol} — {name}"), width="stretch")
        if len(result.trades):
            st.plotly_chart(charts.r_distribution(result.trades), width="stretch")
            st.dataframe(result.trades, width="stretch", hide_index=True)

    with tab_wf:
        grid = PARAM_GRIDS[name]
        st.write("Each window tunes these parameters on its in-sample 70%, "
                 "then trades the unseen 30%:")
        st.json(grid, expanded=False)
        if st.button("Run walk-forward", type="primary"):
            try:
                with st.spinner("Optimising and testing 5 windows…"):
                    st.session_state["wf"] = (symbol, name, walk_forward(df, strategy, grid, config))
            except ValueError as exc:
                st.session_state.pop("wf", None)
                st.error(str(exc))
        stored = st.session_state.get("wf")
        if stored and stored[:2] == (symbol, name):
            wf = stored[2]
            s = wf.summary()
            metric_row([
                ("OOS expectancy", f"{s['oos_expectancy_r']:+.2f}R"),
                ("OOS Sharpe", f"{s['oos_sharpe']:.2f}"),
                ("OOS max drawdown", f"{s['oos_max_drawdown']:.1%}"),
                ("OOS trades", str(s["oos_trades"])),
                ("OOS profitable", "Yes" if s["oos_profitable"] else "No"),
            ])
            if not s["oos_significant"]:
                st.warning("Fewer than 30 out-of-sample trades: not statistically meaningful.")
            if s["overfit_warnings"]:
                st.warning(f"{s['overfit_warnings']} of {s['windows']} windows tuned more than "
                           "1 parameter per 10 in-sample trades (overfitting risk).")
            st.plotly_chart(charts.walk_forward_chart(wf), width="stretch")
            st.dataframe(pd.DataFrame([{
                "window": w.window,
                "out-of-sample": f"{w.out_sample_start:%Y-%m-%d} → {w.out_sample_end:%Y-%m-%d}",
                "parameters": str(w.params),
                "IS trades": w.in_sample_metrics["n_trades"],
                "IS expectancy R": w.in_sample_metrics["expectancy_r"],
                "OOS trades": w.out_sample_metrics["n_trades"],
                "OOS expectancy R": w.out_sample_metrics["expectancy_r"],
                "OOS return": w.out_sample_metrics["total_return"],
            } for w in wf.windows]), width="stretch", hide_index=True)

    with tab_cmp:
        table = compare_strategies(df, STRATEGIES, config)
        st.dataframe(
            table[["cagr", "total_return", "sharpe", "sortino", "max_drawdown",
                   "n_trades", "win_rate", "profit_factor", "expectancy_r", "significant"]],
            width="stretch")
        st.caption("Same data, costs and risk rules for every row. "
                   "Buy & hold is the benchmark.")


def page_portfolio() -> None:
    st.title("Portfolio Monitor")
    st.caption("Positions are entered here by hand, one row per filled part. Nothing is "
               "read from or sent to a broker, and the table is not saved between sessions.")

    c1, c2, c3 = st.columns(3)
    cash = c1.number_input("Cash (USD)", 0.0, 1e12, 10_000.0, step=1_000.0)
    drawdown = c2.number_input("Drawdown from equity peak %", 0.0, 100.0, 0.0, step=1.0) / 100
    example = c3.toggle("Load fictional example rows")

    start = EXAMPLE_PORTFOLIO if example else EXAMPLE_PORTFOLIO.iloc[0:0]
    table = st.data_editor(
        start, num_rows="dynamic", width="stretch", hide_index=True,
        key=f"positions-{example}",
        column_config={
            "market": st.column_config.SelectboxColumn(options=["US", "UAE"], default="US"),
            "currency": st.column_config.SelectboxColumn(options=["USD", "AED"], default="USD"),
            "part": st.column_config.NumberColumn(min_value=1, max_value=3, step=1, default=1),
        },
    )
    table = table.dropna(subset=["symbol"])
    if table.empty:
        st.info("Add your positions to the table above to see risk, exposure and alerts.")
        return
    if table.drop(columns=["sector"]).isna().any().any():
        st.error("Every row needs all fields filled in (sector is optional).")
        return

    limits = RiskLimits.from_yaml()
    try:
        frame = table.assign(entry_time=pd.Timestamp.today().normalize())
        prices = dict(zip(table["symbol"], table["current_price"]))
        tracker = PortfolioTracker.from_frame(frame[CSV_COLUMNS], prices, cash)
    except ValueError as exc:
        st.error(f"Could not read the positions: {exc}")
        return
    sector_map = {s: sec for s, sec in zip(table["symbol"], table["sector"]) if pd.notna(sec)}
    snap = PortfolioMonitor(limits).snapshot(tracker, sector_map, drawdown)

    metric_row([
        ("Equity", f"${snap['equity']:,.0f}"),
        ("Invested", f"${snap['positions_value']:,.0f}"),
        ("Unrealized P&L", f"${snap['unrealized_pnl']:+,.0f}"),
        ("Open risk to stops", f"{snap['open_risk_pct']:.2f}%"),
        ("Alerts", str(len(snap["alerts"]))),
    ])

    show = {"critical": st.error, "warning": st.warning, "info": st.info}
    for alert in snap["alerts"]:
        show[alert.level](alert.message)
    if not snap["alerts"]:
        st.success("No alerts: all positions are inside their limits.")

    st.dataframe(snap["positions"], width="stretch", hide_index=True, column_config={
        "weight_pct": st.column_config.NumberColumn("weight %", format="%.1f"),
        "pnl_pct": st.column_config.NumberColumn("P&L %", format="%.1f"),
        "value_usd": st.column_config.NumberColumn(format="$%.0f"),
        "unrealized_pnl_usd": st.column_config.NumberColumn("P&L USD", format="$%.0f"),
        "risk_usd": st.column_config.NumberColumn(format="$%.0f"),
    })
    left, mid, right = st.columns(3)
    left.plotly_chart(charts.exposure_chart(snap["by_sector"], cash, "By sector"), width="stretch")
    mid.plotly_chart(charts.exposure_chart(snap["by_market"], cash, "By market"), width="stretch")
    right.plotly_chart(charts.exposure_chart(snap["by_currency"], cash, "By currency"),
                       width="stretch")

    with st.expander("Check a proposed trade against the risk rules"):
        t1, t2, t3, t4 = st.columns(4)
        entry = t1.number_input("Entry price", 0.01, 1e9, 100.0)
        stop = t2.number_input("Stop price", 0.01, 1e9, 90.0)
        target = t3.number_input("Target price", 0.01, 1e9, 125.0)
        sector = t4.selectbox("Sector", ["(none)"] + sorted(set(sector_map.values())))
        by_sector = snap["by_sector"]["value_usd"]
        decision = RiskEngine(limits).evaluate_trade(
            entry, stop, target, snap["equity"], drawdown,
            sector_exposure=float(by_sector.get(sector, 0.0)))
        if decision.approved:
            plan = decision.plan
            st.success(f"Within the rules — reward:risk {decision.reward_risk:.2f}. "
                       f"Planned loss if stopped: ${plan.risk_dollars:,.0f}.")
            st.dataframe(pd.DataFrame([{
                "part": p.part, "price": p.price, "shares": round(p.shares, 4),
                "cost": round(p.price * p.shares, 2),
            } for p in plan.parts]), hide_index=True)
            for w in decision.warnings:
                st.warning(w)
        else:
            for reason in decision.reasons:
                st.error(reason)


def page_weekly_review() -> None:
    import json

    from quant.config import get_monitoring_config, project_root

    st.title("Weekly Review")
    reports = project_root() / get_monitoring_config().get("weekly_review", {}).get(
        "reports_dir", "reports/weekly")
    files = sorted(reports.glob("*.json"))
    if not files:
        st.info("No review has run yet. Generate one with `python -m quant.review --no-refresh`.")
        return

    history = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    latest = history[-1]
    failed = [k for k, ok in latest["integrity"].items() if not ok]
    if failed:
        st.error("Failed checks: " + ", ".join(failed))
    else:
        st.success(f"All integrity checks passed ({latest['date']}).")

    if len(history) > 1:
        st.subheader("Trend across reviews")
        rows = []
        for review in history:
            row = {"date": review["date"]}
            for name, m in review.get("walk_forward_pooled", {}).items():
                row[f"{name} Avg R"] = m.get("avg_r")
            row["MC calibration gap"] = review.get("monte_carlo", {}).get("calib_gap_target")
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    choice = st.selectbox("Report", [f.stem for f in reversed(files)])
    md = reports / f"{choice}.md"
    st.markdown(md.read_text(encoding="utf-8") if md.exists() else "_No markdown for this date._")


# ── Router ────────────────────────────────────────────────────────────────────

def main() -> None:
    st.sidebar.title("⏱ Quant Time Machine")
    page = st.sidebar.radio("Page", PAGES)
    st.sidebar.divider()

    if page == "Portfolio":
        page_portfolio()
    elif page == "Weekly Review":
        page_weekly_review()
    else:
        frames = load_frames()
        if frames:
            symbol, df = pick_symbol(frames)
            if page == "Scanner":
                page_scanner(frames, symbol, df)
            elif page == "Smart Money Map":
                page_smart_money(symbol, df)
            elif page == "Simulation":
                page_simulation(symbol, df)
            else:
                page_strategy_lab(symbol, df)

    st.sidebar.divider()
    st.sidebar.caption("Research and paper trading only. This app never places orders.")


main()
