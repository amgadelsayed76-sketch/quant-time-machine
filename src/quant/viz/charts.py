"""Plotly figure builders for the dashboard. Pure functions: data in, Figure out."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from quant.backtesting.walk_forward import WalkForwardResult
from quant.models.simulation import SimResult
from quant.smart_money.engine import SmartMoneyResult

UP, DOWN = "#26a69a", "#ef5350"
BLUE, ORANGE, PURPLE, GREY = "#42a5f5", "#ffa726", "#ab47bc", "#9e9e9e"
EMA_COLORS = {"ema20": ORANGE, "ema50": BLUE, "ema100": PURPLE, "ema200": "#ec407a"}


def _candles(df: pd.DataFrame, name: str = "Price") -> go.Candlestick:
    return go.Candlestick(
        x=df.index, open=df["open"], high=df["high"], low=df["low"], close=df["close"],
        name=name, increasing_line_color=UP, decreasing_line_color=DOWN, showlegend=False,
    )


def _base_layout(fig: go.Figure, title: str, height: int) -> go.Figure:
    fig.update_layout(
        title=title, height=height, margin=dict(l=10, r=10, t=50, b=10),
        hovermode="x unified", xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1),
    )
    return fig


def price_chart(df: pd.DataFrame, title: str = "", max_bars: int = 300) -> go.Figure:
    """Candles with EMAs and Bollinger Bands, volume, and RSI.

    `df` is the output of TechnicalAnalysisEngine.compute(); indicator columns
    that are absent are simply not drawn.
    """
    df = df.tail(max_bars)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=[0.62, 0.16, 0.22])
    fig.add_trace(_candles(df), row=1, col=1)

    for col, color in EMA_COLORS.items():
        if col in df and df[col].notna().any():
            fig.add_trace(go.Scatter(x=df.index, y=df[col], name=col.upper(),
                                     line=dict(color=color, width=1.3)), row=1, col=1)
    if {"bb_upper", "bb_lower"} <= set(df.columns):
        fig.add_trace(go.Scatter(x=df.index, y=df["bb_upper"], name="BB upper",
                                 line=dict(color=GREY, width=1, dash="dot"),
                                 showlegend=False), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["bb_lower"], name="Bollinger",
                                 line=dict(color=GREY, width=1, dash="dot"),
                                 fill="tonexty", fillcolor="rgba(158,158,158,0.08)"),
                      row=1, col=1)
    if "vwap" in df:
        # Hidden until clicked in the legend: an all-history VWAP sits far from recent price.
        fig.add_trace(go.Scatter(x=df.index, y=df["vwap"], name="VWAP", visible="legendonly",
                                 line=dict(color="#26c6da", width=1, dash="dash")), row=1, col=1)

    colors = [UP if c >= o else DOWN for o, c in zip(df["open"], df["close"])]
    fig.add_trace(go.Bar(x=df.index, y=df["volume"], name="Volume",
                         marker_color=colors, showlegend=False), row=2, col=1)

    rsi_col = next((c for c in df.columns if c.startswith("rsi") and c[3:].isdigit()), None)
    if rsi_col:
        fig.add_trace(go.Scatter(x=df.index, y=df[rsi_col], name="RSI",
                                 line=dict(color=PURPLE, width=1.3), showlegend=False),
                      row=3, col=1)
        for level in (30, 70):
            fig.add_hline(y=level, line=dict(color=GREY, width=1, dash="dash"), row=3, col=1)
        fig.update_yaxes(range=[0, 100], title_text="RSI", row=3, col=1)

    fig.update_yaxes(title_text="Volume", row=2, col=1)
    return _base_layout(fig, title, 720)


def smart_money_chart(result: SmartMoneyResult, title: str = "", max_bars: int = 250) -> go.Figure:
    """Candles with order blocks, fair value gaps, liquidity pools, BOS/CHoCH and sweeps."""
    full = result.df
    df = full.tail(max_bars)
    first, last = df.index[0], df.index[-1]
    offset = len(full) - len(df)

    fig = go.Figure(_candles(df))

    def zone(start_pos: int, top: float, bottom: float, color: str, label: str) -> None:
        x0 = full.index[max(start_pos, offset)]
        fig.add_shape(type="rect", x0=x0, x1=last, y0=bottom, y1=top,
                      fillcolor=color, opacity=0.22, line=dict(color=color, width=1),
                      layer="below")
        fig.add_annotation(x=last, y=top, text=label, showarrow=False, xanchor="right",
                           yanchor="bottom", font=dict(size=10, color=color))

    for block in result.order_blocks:
        zone(block.index, block.top, block.bottom,
             UP if block.direction == "bullish" else DOWN,
             "Bull OB" if block.direction == "bullish" else "Bear OB")
    for gap in result.fvgs:
        zone(gap.index, gap.top, gap.bottom,
             BLUE if gap.direction == "bullish" else ORANGE, "FVG")

    for pool in result.liquidity_pools:
        color = DOWN if pool.direction == "buy_side" else UP
        label = "Equal highs" if pool.direction == "buy_side" else "Equal lows"
        fig.add_shape(type="line", x0=full.index[max(pool.last_touch, offset)], x1=last,
                      y0=pool.price, y1=pool.price, line=dict(color=color, width=1, dash="dash"))
        fig.add_annotation(x=last, y=pool.price, text=f"{label} x{pool.strength}",
                           showarrow=False, xanchor="right", yanchor="bottom",
                           font=dict(size=10, color=color))

    if "equilibrium" in df:
        fig.add_trace(go.Scatter(x=df.index, y=df["equilibrium"], name="Equilibrium",
                                 line=dict(color=GREY, width=1, dash="dot")))

    markers = [
        ("bos_bull", "BOS", "triangle-up", UP, "low", 0.995),
        ("choch_bull", "CHoCH", "star", UP, "low", 0.995),
        ("bos_bear", "BOS", "triangle-down", DOWN, "high", 1.005),
        ("choch_bear", "CHoCH", "star", DOWN, "high", 1.005),
        ("sweep_above", "Sweep", "x", ORANGE, "high", 1.01),
        ("sweep_below", "Sweep", "x", BLUE, "low", 0.99),
    ]
    for col, label, symbol, color, anchor, factor in markers:
        hits = df[df[col] == 1]
        if hits.empty:
            continue
        side = "bullish" if color in (UP, BLUE) else "bearish"
        fig.add_trace(go.Scatter(
            x=hits.index, y=hits[anchor] * factor, mode="markers",
            name=f"{label} ({side})" if label != "Sweep" else f"Sweep {col[6:]}",
            marker=dict(symbol=symbol, size=10, color=color),
        ))

    fig.update_xaxes(range=[first, last + (last - first) * 0.02])
    # Keep the view on visible price: old zones far from it must not squash the candles.
    pad = (df["high"].max() - df["low"].min()) * 0.05
    fig.update_yaxes(range=[df["low"].min() - pad, df["high"].max() + pad])
    return _base_layout(fig, title, 680)


def monte_carlo_fan(result: SimResult) -> go.Figure:
    """5th / 50th / 95th percentile of the trade's value over time (1.0 = entry)."""
    cfg = result.config
    x = list(range(len(result.equity_p50)))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=result.equity_p95, name="95th percentile",
                             line=dict(color=UP, width=1)))
    fig.add_trace(go.Scatter(x=x, y=result.equity_p5, name="5th percentile",
                             line=dict(color=DOWN, width=1),
                             fill="tonexty", fillcolor="rgba(66,165,245,0.12)"))
    fig.add_trace(go.Scatter(x=x, y=result.equity_p50, name="Median",
                             line=dict(color=BLUE, width=2.5)))
    fig.add_hline(y=1 + cfg.reward_per_share / cfg.entry_price,
                  line=dict(color=UP, dash="dash"), annotation_text="Target")
    fig.add_hline(y=1 - cfg.risk_per_share / cfg.entry_price,
                  line=dict(color=DOWN, dash="dash"), annotation_text="Stop")
    fig.update_xaxes(title_text=f"Bars ({cfg.timeframe})")
    fig.update_yaxes(title_text="Trade value (entry = 1.0)")
    return _base_layout(fig, f"{cfg.symbol} — {result.n_paths_run:,} simulated paths", 460)


def outcome_chart(result: SimResult) -> go.Figure:
    labels = ["Target first", "Stop first", "Neither"]
    values = [result.prob_target_first, result.prob_stop_first, result.prob_neither]
    fig = go.Figure(go.Bar(
        x=labels, y=values, marker_color=[UP, DOWN, GREY],
        text=[f"{v:.1%}" for v in values], textposition="outside",
    ))
    fig.update_yaxes(tickformat=".0%", range=[0, max(values) * 1.2 + 0.05])
    return _base_layout(fig, "Which level is reached first", 360)


def equity_chart(curves: dict[str, pd.Series], title: str = "Equity") -> go.Figure:
    """Equity curves (first one is the strategy) with the strategy's drawdown below."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        row_heights=[0.72, 0.28])
    palette = [BLUE, GREY, ORANGE, PURPLE, UP]
    for k, (name, series) in enumerate(curves.items()):
        fig.add_trace(go.Scatter(x=series.index, y=series, name=name,
                                 line=dict(color=palette[k % len(palette)],
                                           width=2.2 if k == 0 else 1.3)), row=1, col=1)
    main = next(iter(curves.values()))
    drawdown = main / main.cummax() - 1
    fig.add_trace(go.Scatter(x=drawdown.index, y=drawdown, name="Drawdown", showlegend=False,
                             line=dict(color=DOWN, width=1), fill="tozeroy",
                             fillcolor="rgba(239,83,80,0.25)"), row=2, col=1)
    fig.update_yaxes(tickformat=".0%", title_text="Drawdown", row=2, col=1,
                     range=[min(float(drawdown.min()) * 1.1, -0.02), 0.005])
    return _base_layout(fig, title, 520)


def walk_forward_chart(result: WalkForwardResult) -> go.Figure:
    """Chained out-of-sample equity with each window shaded."""
    eq = result.oos_equity
    fig = go.Figure(go.Scatter(x=eq.index, y=eq, name="Out-of-sample equity",
                               line=dict(color=BLUE, width=2.2)))
    for w in result.windows:
        fig.add_vrect(x0=w.out_sample_start, x1=w.out_sample_end,
                      fillcolor=GREY, opacity=0.10 if w.window % 2 else 0.03, line_width=0,
                      annotation_text=f"W{w.window}", annotation_position="top left")
    return _base_layout(fig, "Walk-forward: out-of-sample equity", 440)


def r_distribution(trades: pd.DataFrame) -> go.Figure:
    values = trades["pnl_r"]
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=values[values > 0], name="Winners", marker_color=UP,
                               xbins=dict(size=0.25)))
    fig.add_trace(go.Histogram(x=values[values <= 0], name="Losers", marker_color=DOWN,
                               xbins=dict(size=0.25)))
    fig.update_layout(barmode="overlay", bargap=0.05)
    fig.update_xaxes(title_text="Result (R multiples)")
    return _base_layout(fig, "Trade results", 360)


def exposure_chart(grouped: pd.DataFrame, cash_usd: float, title: str) -> go.Figure:
    """Donut of exposure groups (output of group_exposure) plus cash."""
    labels = list(grouped.index) + ["Cash"]
    values = list(grouped["value_usd"]) + [max(cash_usd, 0.0)]
    palette = [BLUE, ORANGE, PURPLE, UP, "#ec407a", "#26c6da"]
    colors = [palette[k % len(palette)] for k in range(len(grouped))] + [GREY]
    fig = go.Figure(go.Pie(labels=labels, values=values, hole=0.55, sort=False,
                           textinfo="label+percent", marker=dict(colors=colors)))
    fig.update_layout(showlegend=False)
    return _base_layout(fig, title, 360)
