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

PAGES = ["Scanner", "Smart Money Map", "Simulation", "Strategy Lab", "Portfolio", "Weekly Review", "Monte Carlo Time-to-Target", "USD & FX Intelligence"]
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


# ── Page: Monte Carlo Time-to-Target (v1.1.0) ─────────────────────────────────

def page_ttt(symbol: str, df: pd.DataFrame) -> None:  # noqa: C901
    """Monte Carlo Time-to-Target probability matrix page."""
    try:
        from quant.models.time_to_target import TTTConfig
        from quant.simulation.time_to_target import TimeToTargetEngine
    except ImportError as exc:
        st.error(f"Time-to-Target engine not available: {exc}")
        return

    st.header("Monte Carlo Time-to-Target")
    st.caption(
        "IS_PAPER=True | EXECUTION_BLOCKED=True | READ_ONLY=True — "
        "Research only. No orders are placed by this page."
    )

    close = df["close"] if "close" in df.columns else df.iloc[:, 3]

    # ── Inputs ─────────────────────────────────────────────────────────────────
    col1, col2, col3 = st.columns(3)
    with col1:
        entry = st.number_input("Entry Price ($)", min_value=0.01,
                                value=float(round(close.iloc[-1], 2)), step=0.01)
    with col2:
        stop = st.number_input("Stop Level ($)", min_value=0.01,
                               value=float(round(close.iloc[-1] * 0.92, 2)), step=0.01)
    with col3:
        n_paths = st.selectbox("Paths", [10_000, 50_000, 100_000], index=0)

    col4, col5 = st.columns(2)
    with col4:
        model = st.selectbox("Model", ["bootstrap", "gbm", "regime"])
    with col5:
        uncertainty = st.checkbox("History uncertainty band (slower)", value=False)

    tgt_pcts_raw = st.multiselect(
        "Target % gains",
        options=[0.10, 0.20, 0.30, 0.50],
        default=[0.10, 0.20, 0.30, 0.50],
        format_func=lambda x: f"+{x:.0%}",
    )
    if not tgt_pcts_raw:
        st.warning("Select at least one target.")
        return

    if stop >= entry:
        st.error("Stop must be below entry price.")
        return

    if st.button("Run Simulation", type="primary"):
        try:
            cfg = TTTConfig(
                symbol=symbol,
                entry_price=entry,
                stop_price=stop,
                target_pcts=sorted(tgt_pcts_raw),
                horizons=[21, 63, 126, 189, 252],
                n_paths=n_paths,
                model=model,
                seed=None,
            )
        except Exception as exc:
            st.error(f"Config error: {exc}")
            return

        with st.spinner(f"Running {n_paths:,} paths ({model}) …"):
            try:
                engine = TimeToTargetEngine(log_dir=None)
                result = engine.run_from_prices(close, cfg, uncertainty=uncertainty)
            except Exception as exc:
                st.error(f"Simulation error: {exc}")
                return

        st.success(
            f"Done — {result.bars_used} bars used, seed {result.seed_used}, "
            f"data as of {result.data_as_of}"
        )

        if result.drift_disclosure:
            st.warning(result.drift_disclosure)

        # ── Probability heatmap ──────────────────────────────────────────────
        st.subheader("P(Target First) — probability matrix")
        horizon_labels = [f"{h}d" for h in cfg.horizons]
        tgt_labels = [f"+{p:.0%} (${cfg.entry_price * (1+p):.2f})" for p in cfg.target_pcts]

        mat = pd.DataFrame(
            result.prob_target,
            index=tgt_labels,
            columns=horizon_labels,
        )
        st.dataframe(mat.style.format("{:.1%}").background_gradient(
            axis=None, cmap="RdYlGn", vmin=0, vmax=0.6
        ))

        # ── Full table (target / stop / neither) ─────────────────────────────
        st.subheader("Full probability table")
        rows = []
        for ti, tpct in enumerate(cfg.target_pcts):
            for hi, h in enumerate(cfg.horizons):
                rows.append({
                    "Target": f"+{tpct:.0%}",
                    "Target $": f"${cfg.entry_price * (1+tpct):.2f}",
                    "Horizon": f"{h}d",
                    "P(target first)": f"{result.prob_target[ti][hi]:.1%}",
                    "95% CI": f"[{result.prob_target_ci95[ti][hi][0]:.1%}, {result.prob_target_ci95[ti][hi][1]:.1%}]",
                    "P(stop first)": f"{result.prob_stop[ti][hi]:.1%}",
                    "P(neither)": f"{result.prob_neither[ti][hi]:.1%}",
                })
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

        # ── FPT statistics ───────────────────────────────────────────────────
        st.subheader("First Passage Time statistics (unconditional on stop)")
        fpt_rows = []
        for fs in result.fpt_stats:
            fpt_rows.append({
                "Target": f"+{fs.target_pct:.0%}",
                "Target $": f"${fs.target_price:.2f}",
                "Hit rate (ever)": f"{fs.hit_rate_unconditional:.1%}",
                "Median FPT": f"{fs.fpt_median:.0f}d" if fs.fpt_median else "—",
                "P25": f"{fs.fpt_p25:.0f}d" if fs.fpt_p25 else "—",
                "P75": f"{fs.fpt_p75:.0f}d" if fs.fpt_p75 else "—",
                "P90": f"{fs.fpt_p90:.0f}d" if fs.fpt_p90 else "—",
            })
        st.dataframe(pd.DataFrame(fpt_rows), use_container_width=True)

        # ── History uncertainty band ─────────────────────────────────────────
        if result.history_uncertainty and uncertainty:
            st.subheader("History uncertainty band (30 resamples)")
            st.caption(result.history_uncertainty.get("note", ""))
            band = result.history_uncertainty["prob_target"]
            tgt_labels_short = [f"+{p:.0%}" for p in cfg.target_pcts]
            band_df = pd.DataFrame({
                "Target": tgt_labels_short * len(cfg.horizons),
                "Horizon": [f"{h}d" for h in cfg.horizons for _ in cfg.target_pcts],
                "p5": [band["p5"][ti][hi]
                        for hi in range(len(cfg.horizons))
                        for ti in range(len(cfg.target_pcts))],
                "p50": [band["p50"][ti][hi]
                         for hi in range(len(cfg.horizons))
                         for ti in range(len(cfg.target_pcts))],
                "p95": [band["p95"][ti][hi]
                         for hi in range(len(cfg.horizons))
                         for ti in range(len(cfg.target_pcts))],
            })
            st.dataframe(band_df.style.format({
                "p5": "{:.1%}", "p50": "{:.1%}", "p95": "{:.1%}"
            }), use_container_width=True)

        st.caption(
            f"Seed {result.seed_used} | {result.config.n_paths:,} paths | "
            f"model={result.config.model} | computed {result.computed_at.strftime('%Y-%m-%d %H:%M UTC')}"
        )


# ── USD & FX Intelligence page ───────────────────────────────────────────────

@st.cache_data(show_spinner="Loading FX Intelligence…", ttl=3600)
def _fx_snapshot() -> dict:
    """Fetch and cache the FX Intelligence snapshot for one hour."""
    try:
        from quant.fx.integration import fx_intelligence_snapshot
        snap = fx_intelligence_snapshot()
        return snap.to_dict()
    except Exception as exc:
        return {"error": str(exc), "usd_regime": "NEUTRAL", "usd_score": 0.0,
                "usd_emoji": "🟡", "dxy_price": None, "dxy_change_1d": None,
                "dxy_change_1w": None, "dxy_change_1m": None, "rsi_14": None,
                "above_sma20": None, "above_sma50": None, "above_sma200": None,
                "reasoning": [], "warnings": [str(exc)], "csi_scores": {},
                "csi_ranked": [], "usd_rank": -1, "source": "unavailable",
                "as_of": None, "computed_at": ""}


@st.cache_data(show_spinner="Running DXY impact analysis…", ttl=3600)
def _fx_impact(tickers_key: str) -> dict:
    """Run DXY impact analysis; cached by ticker list."""
    tickers = [t.strip() for t in tickers_key.split(",") if t.strip()]
    try:
        from quant.fx.dxy_impact import DXYImpactAnalyzer
        analyzer = DXYImpactAnalyzer()
        results = analyzer.run(tickers=tickers, period="2y")
        return {t: r.to_dict() for t, r in results.items()}
    except Exception as exc:
        return {"error": str(exc)}


def page_fx_intelligence() -> None:
    st.title("USD & FX Intelligence")
    st.caption(
        "Research only. DXY data from Yahoo Finance (DX-Y.NYB). "
        "Nothing here places or suggests an order."
    )

    snap = _fx_snapshot()

    if "error" in snap:
        st.error(f"FX engine error: {snap['error']}")
        st.info("Ensure `yfinance` and `scipy` are installed in the project venv. "
                "Run: `.venv\\Scripts\\pip install yfinance scipy`")
        return

    # ── Section 1: DXY Regime ─────────────────────────────────────────────────
    st.subheader("1 · USD Regime")
    regime = snap.get("usd_regime", "NEUTRAL")
    score = snap.get("usd_score", 0.0)
    emoji = snap.get("usd_emoji", "🟡")
    regime_colors = {
        "STRONG_BULLISH": "green", "MODERATE_BULLISH": "green",
        "NEUTRAL": "orange",
        "MODERATE_BEARISH": "red", "STRONG_BEARISH": "red",
    }
    color = regime_colors.get(regime, "gray")

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("USD Regime", f"{emoji} {regime.replace('_', ' ')}")
    col2.metric("Regime Score", f"{score:+.2f} / ±2.0")
    col3.metric("DXY Price", f"{snap['dxy_price']:.3f}" if snap.get("dxy_price") else "—")
    col4.metric("1-Day Δ", f"{snap['dxy_change_1d']:+.2f}%" if snap.get("dxy_change_1d") else "—")
    col5.metric("1-Week Δ", f"{snap['dxy_change_1w']:+.2f}%" if snap.get("dxy_change_1w") else "—")

    # ── Section 2: DXY Technical ──────────────────────────────────────────────
    st.subheader("2 · DXY Technical Context")
    col_a, col_b, col_c, col_d, col_e = st.columns(5)
    rsi = snap.get("rsi_14")
    col_a.metric("RSI-14", f"{rsi:.1f}" if rsi else "—")
    col_b.metric("1-Month Δ", f"{snap['dxy_change_1m']:+.2f}%" if snap.get("dxy_change_1m") else "—")

    def _bool_badge(val: bool | None, true_label: str, false_label: str) -> str:
        if val is True:
            return f"✅ {true_label}"
        if val is False:
            return f"❌ {false_label}"
        return "—"

    col_c.metric("vs SMA-20", _bool_badge(snap.get("above_sma20"), "Above", "Below"))
    col_d.metric("vs SMA-50", _bool_badge(snap.get("above_sma50"), "Above", "Below"))
    col_e.metric("vs SMA-200", _bool_badge(snap.get("above_sma200"), "Above", "Below"))

    # ── Section 3: Scoring reasoning ─────────────────────────────────────────
    with st.expander("Scoring reasoning"):
        for line in snap.get("reasoning", []):
            st.write(f"• {line}")
        for w in snap.get("warnings", []):
            st.warning(w)
        st.caption(f"Source: {snap.get('source', '—')} | As of: {snap.get('as_of', '—')}")

    # ── Section 4: Currency Strength Index ───────────────────────────────────
    st.subheader("3 · Currency Strength Index (8 Majors)")
    csi = snap.get("csi_scores", {})
    ranked = snap.get("csi_ranked", [])
    usd_rank = snap.get("usd_rank", -1)

    if csi:
        csi_df = pd.DataFrame([
            {"Currency": c, "CSI Score (0-100)": round(csi.get(c, 0), 1),
             "Rank": ranked.index(c) + 1 if c in ranked else "—"}
            for c in (ranked if ranked else sorted(csi.keys()))
        ])
        st.dataframe(
            csi_df.style.background_gradient(subset=["CSI Score (0-100)"],
                                              cmap="RdYlGn", vmin=0, vmax=100),
            use_container_width=True, hide_index=True,
        )
        st.caption(f"USD rank: #{usd_rank} of 8 majors")
    else:
        st.info("Currency strength data not available.")

    # ── Section 5: DXY Impact Analysis ───────────────────────────────────────
    st.subheader("4 · DXY Impact on US Equities")

    from quant.fx.dxy_impact import DEFAULT_TICKERS
    default_tickers_str = ",".join(DEFAULT_TICKERS[:8])
    ticker_input = st.text_input(
        "Tickers (comma separated)", value=default_tickers_str,
        help="Analyse DXY correlation for these symbols",
    )

    if st.button("Run DXY Impact Analysis", type="primary"):
        with st.spinner("Downloading 2 years of data and running correlations…"):
            impact = _fx_impact(ticker_input)

        if "error" in impact:
            st.error(f"Impact analysis failed: {impact['error']}")
        else:
            rows = []
            for ticker, data in sorted(impact.items()):
                corr_60 = next(
                    (r for r in data.get("correlation_rows", []) if r["window"] == 60), None
                )
                rows.append({
                    "Ticker": ticker,
                    "Sector": data.get("sector", "—"),
                    "Exposure": data.get("exposure_label", "—"),
                    "Score": round(data.get("exposure_score", 0), 3),
                    "Pearson (60d)": round(corr_60["pearson"], 3) if corr_60 and corr_60.get("pearson") else None,
                    "Beta/DXY (60d)": round(corr_60["beta_to_dxy"], 3) if corr_60 and corr_60.get("beta_to_dxy") else None,
                    "R² (60d)": round(corr_60["r_squared"], 3) if corr_60 and corr_60.get("r_squared") else None,
                    "N bars": data.get("n_bars", 0),
                })
            impact_df = pd.DataFrame(rows)

            def _color_exposure(val: str) -> str:
                if "Negative" in val:
                    return "color: red"
                if "Positive" in val:
                    return "color: green"
                return ""

            st.dataframe(
                impact_df.style.applymap(_color_exposure, subset=["Exposure"]).format(
                    {"Score": "{:+.3f}", "Pearson (60d)": "{:.3f}",
                     "Beta/DXY (60d)": "{:.3f}", "R² (60d)": "{:.3f}"}
                ),
                use_container_width=True, hide_index=True,
            )

            # ── Section 6: Scenario simulator ────────────────────────────────
            st.subheader("5 · Scenario Simulator")
            st.caption("Impact on selected stock if DXY moves by:")
            tickers_list = sorted(impact.keys())
            sel_ticker = st.selectbox("Stock", tickers_list)
            sel_data = impact[sel_ticker]
            scenarios = sel_data.get("scenario_impact", {})
            if scenarios:
                scen_rows = [
                    {"DXY Move": k.replace("dxy_", "DXY ").replace("_", " %→ "),
                     "Estimated Equity Impact (%)": v}
                    for k, v in scenarios.items() if v is not None
                ]
                st.dataframe(
                    pd.DataFrame(scen_rows).style.format(
                        {"Estimated Equity Impact (%)": "{:+.2f}%"}
                    ),
                    use_container_width=True, hide_index=True,
                )
            else:
                st.info("No scenario data (need beta estimate from 60-day window).")

    # ── Section 7: Data freshness ─────────────────────────────────────────────
    st.subheader("6 · Data Freshness")
    with st.expander("Check FX data integrity"):
        from quant.fx.data_integrity import validate_dxy_snapshot
        from quant.fx.integration import fx_intelligence_snapshot as _snap_fn
        try:
            dxy_snap_dict: dict = {}
            if snap.get("dxy_price"):
                dxy_snap_dict = {
                    "price": snap["dxy_price"],
                    "source": snap.get("source", ""),
                    "as_of": snap.get("as_of", ""),
                    "stale": False,
                }
            result = validate_dxy_snapshot(dxy_snap_dict)
            if result.passed:
                st.success(result.summary())
            else:
                st.error(result.summary())
            for c in result.checks:
                st.write(f"✅ {c}")
            for w in result.warnings:
                st.warning(w)
            for e in result.errors:
                st.error(e)
        except Exception as exc:
            st.error(f"Integrity check failed: {exc}")


# ── Router ────────────────────────────────────────────────────────────────────

def main() -> None:
    st.sidebar.title("⏱ Quant Time Machine")
    page = st.sidebar.radio("Page", PAGES)
    st.sidebar.divider()

    if page == "USD & FX Intelligence":
        page_fx_intelligence()
        return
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
            elif page == "Monte Carlo Time-to-Target":
                page_ttt(symbol, df)
            else:
                page_strategy_lab(symbol, df)

    st.sidebar.divider()
    st.sidebar.caption("Research and paper trading only. This app never places orders.")


main()
