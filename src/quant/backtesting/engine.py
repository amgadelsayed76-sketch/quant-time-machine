"""Bar-by-bar backtesting engine (long-only) — no lookahead by construction.

Strategies emit *raw* signals: a row at bar N describes a decision made on
bar N's close. The engine fills it at the open of bar N+1, so callers never
shift anything themselves.
"""
from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from quant.backtesting.metrics import (
    MIN_TRADES_FOR_SIGNIFICANCE,
    InsufficientTradesWarning,
    compute_metrics,
)
from quant.base import BacktestEngine
from quant.config import get_strategies_config, get_validated_risk_config

TRADE_COLUMNS = [
    "entry_time", "exit_time", "entry_price", "exit_price", "shares",
    "stop", "target", "parts_filled", "bars_held", "result",
    "commission", "pnl", "pnl_r", "return_pct",
]


@dataclass
class BacktestConfig:
    initial_capital: float = 100_000.0
    risk_per_trade: float = 0.01        # fraction of equity risked if every part fills
    max_position_pct: float = 0.10      # cap on the full planned position
    commission_per_trade: float = 1.0   # USD per fill
    slippage_pct: float = 0.001         # adverse, on market fills (entry, stop, time exits)
    entry_parts: int = 3                # three-part entry rule
    scale_in_drop_pct: float = 0.20     # next part after this drop from the previous fill
    min_reward_risk: float = 2.0        # checked at the actual entry fill
    max_holding_bars: int | None = None
    dd_half_size: float = 0.10          # halve size beyond this portfolio drawdown
    dd_halt: float = 0.20               # no new entries beyond this drawdown
    periods_per_year: int = 252
    allow_frictionless: bool = False    # diagnostic only — must be set explicitly

    @classmethod
    def from_yaml(cls, **overrides: Any) -> "BacktestConfig":
        """Build from config/risk.yaml (validated) and config/strategies.yaml."""
        vcfg = get_validated_risk_config()
        defaults = get_strategies_config().get("defaults", {})
        mapping = {
            "initial_capital": vcfg.backtesting.initial_capital,
            "commission_per_trade": vcfg.backtesting.commission_per_trade,
            "slippage_pct": vcfg.backtesting.slippage_pct,
            "risk_per_trade": vcfg.risk.per_trade_pct,
            "max_position_pct": vcfg.risk.max_single_position_pct,
            "min_reward_risk": vcfg.risk.min_reward_risk,
            "dd_half_size": vcfg.risk.max_portfolio_drawdown_half_size,
            "dd_halt": vcfg.risk.max_portfolio_drawdown_halt,
            "entry_parts": defaults.get("entry_parts"),
            "scale_in_drop_pct": defaults.get("scale_in_drop_pct"),
        }
        values = {k: v for k, v in mapping.items() if v is not None}
        values.update(overrides)
        return cls(**values)


@dataclass
class BacktestResult:
    equity: pd.Series
    trades: pd.DataFrame
    metrics: dict
    config: BacktestConfig = field(default_factory=BacktestConfig)

    @property
    def trade_returns(self) -> pd.Series:
        """Per-trade return on account equity — input for Monte Carlo `simulate`."""
        return self.trades["return_pct"]


def make_signals(
    index: pd.Index,
    entry: pd.Series,
    stop: pd.Series,
    target: pd.Series | None = None,
    target_rr: pd.Series | float | None = None,
) -> pd.DataFrame:
    """Signal frame the engine understands.

    Give either an absolute `target` price or `target_rr` (target placed at
    that reward:risk multiple from the actual fill).
    """
    return pd.DataFrame({
        "entry": pd.Series(entry, index=index).fillna(False).astype(bool),
        "stop": pd.Series(stop, index=index, dtype=float),
        "target": pd.Series(np.nan if target is None else target, index=index, dtype=float),
        "target_rr": pd.Series(np.nan if target_rr is None else target_rr,
                               index=index, dtype=float),
    })


def run_backtest(
    df: pd.DataFrame,
    signals: pd.DataFrame,
    config: BacktestConfig | None = None,
) -> BacktestResult:
    """Run a long-only backtest.

    Execution rules
    ---------------
    - Signal on bar N is filled at the open of bar N+1.
    - One position at a time, split into `entry_parts` equal parts; each later
      part is a limit buy `scale_in_drop_pct` below the previous fill, placed
      only while that price is still above the stop.
    - If a bar touches both stop and target, the stop is assumed to fill first.
    - A gap through the stop fills at the open (worse than the stop price).
    - Any position still open on the last bar is closed at that bar's close.
    - Equity is marked to market at every close.
    """
    config = config or BacktestConfig()
    _validate(df, signals, config)

    o = df["open"].to_numpy(dtype=float)
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)
    sig_entry = signals["entry"].to_numpy(dtype=bool)
    sig_stop = signals["stop"].to_numpy(dtype=float)
    sig_target = signals["target"].to_numpy(dtype=float)
    sig_rr = (signals["target_rr"].to_numpy(dtype=float) if "target_rr" in signals
              else np.full(len(df), np.nan))

    slip, fee = config.slippage_pct, config.commission_per_trade
    n = len(df)
    equity = np.empty(n)
    equity[0] = config.initial_capital
    cash = config.initial_capital
    peak = config.initial_capital
    trades: list[dict] = []
    pos: dict | None = None

    def close_position(i: int, price: float, result: str) -> None:
        nonlocal cash, pos
        assert pos is not None
        shares = sum(s for _, s in pos["fills"])
        cost = sum(p * s for p, s in pos["fills"])
        commission = fee * (len(pos["fills"]) + 1)
        cash += shares * price - fee
        pnl = shares * price - cost - commission
        risk = sum((p - pos["stop"]) * s for p, s in pos["fills"])
        trades.append({
            "entry_time": df.index[pos["entry_i"]],
            "exit_time": df.index[i],
            "entry_price": cost / shares,
            "exit_price": price,
            "shares": shares,
            "stop": pos["stop"],
            "target": pos["target"],
            "parts_filled": len(pos["fills"]),
            "bars_held": i - pos["entry_i"],
            "result": result,
            "commission": commission,
            "pnl": pnl,
            "pnl_r": pnl / risk if risk > 0 else 0.0,
            "return_pct": pnl / pos["equity_at_entry"],
        })
        pos = None

    for i in range(1, n):
        entered_now = False
        prev_equity = equity[i - 1]
        peak = max(peak, prev_equity)
        drawdown = 1 - prev_equity / peak

        if pos is None and sig_entry[i - 1] and drawdown < config.dd_halt:
            fill = o[i] * (1 + slip)
            stop = sig_stop[i - 1]
            rr = sig_rr[i - 1]
            if np.isfinite(stop) and 0 < stop < fill:
                target = fill + rr * (fill - stop) if np.isfinite(rr) else sig_target[i - 1]
                reward_risk = (target - fill) / (fill - stop) if np.isfinite(target) else -1.0
                if target > fill and reward_risk >= config.min_reward_risk - 1e-9:
                    risk_fraction = config.risk_per_trade
                    if drawdown >= config.dd_half_size:
                        risk_fraction *= 0.5
                    total_shares = min(
                        prev_equity * risk_fraction / (fill - stop),
                        prev_equity * config.max_position_pct / fill,
                    )
                    part = total_shares / config.entry_parts
                    cash -= part * fill + fee
                    pos = {"entry_i": i, "stop": stop, "target": target,
                           "part_shares": part, "fills": [(fill, part)],
                           "equity_at_entry": prev_equity}
                    entered_now = True

        if pos is not None:
            while len(pos["fills"]) < config.entry_parts:
                limit = pos["fills"][-1][0] * (1 - config.scale_in_drop_pct)
                if limit <= pos["stop"] or l[i] > limit:
                    break
                fill = limit if entered_now else min(o[i], limit)
                cash -= pos["part_shares"] * fill + fee
                pos["fills"].append((fill, pos["part_shares"]))

            stop, target = pos["stop"], pos["target"]
            if not entered_now and o[i] <= stop:
                close_position(i, o[i] * (1 - slip), "stop")
            elif l[i] <= stop:
                close_position(i, stop * (1 - slip), "stop")
            elif not entered_now and o[i] >= target:
                close_position(i, o[i], "target")
            elif h[i] >= target:
                close_position(i, target, "target")
            elif (config.max_holding_bars is not None
                  and i - pos["entry_i"] >= config.max_holding_bars):
                close_position(i, c[i] * (1 - slip), "time")
            elif i == n - 1:
                close_position(i, c[i] * (1 - slip), "end_of_data")

        held = sum(s for _, s in pos["fills"]) if pos is not None else 0.0
        equity[i] = cash + held * c[i]

    equity_series = pd.Series(equity, index=df.index, name="equity")
    trades_df = pd.DataFrame(trades, columns=TRADE_COLUMNS)

    # QTM-012 (RC5 Section 18): warn when the trade count is too small to be statistically
    # meaningful. The rule-of-thumb minimum of 30 is documented in CLAUDE.md and
    # quantitative-research.md ("must be statistically significant, >= 30").
    n_trades = len(trades_df)
    if n_trades < MIN_TRADES_FOR_SIGNIFICANCE:
        warnings.warn(
            f"QTM-012: backtest produced only {n_trades} trade(s) "
            f"(minimum for statistical significance: {MIN_TRADES_FOR_SIGNIFICANCE}). "
            "Metrics are unreliable — extend the data window or loosen entry rules.",
            InsufficientTradesWarning,
            stacklevel=2,
        )

    metrics = compute_metrics(equity_series, trades_df, config.periods_per_year)
    return BacktestResult(equity_series, trades_df, metrics, config)


def _validate(df: pd.DataFrame, signals: pd.DataFrame, config: BacktestConfig) -> None:
    missing = {"open", "high", "low", "close"} - set(df.columns)
    if missing:
        raise ValueError(f"backtest: missing price columns {missing}")
    missing = {"entry", "stop", "target"} - set(signals.columns)
    if missing:
        raise ValueError(f"backtest: missing signal columns {missing}")
    if len(df) < 2:
        raise ValueError("backtest: need at least 2 bars")
    if not df.index.equals(signals.index):
        raise ValueError("backtest: signals index must match the price index")
    if df[["open", "high", "low", "close"]].isna().any().any():
        raise ValueError("backtest: NaN values in price data")
    if config.entry_parts < 1:
        raise ValueError("backtest: entry_parts must be >= 1")
    if (config.commission_per_trade == 0.0 and config.slippage_pct == 0.0
            and not config.allow_frictionless):
        raise ValueError(
            "frictionless backtest detected: set commission_per_trade > 0 or "
            "slippage_pct > 0, or pass allow_frictionless=True for diagnostic runs only"
        )


class Backtester(BacktestEngine):
    """`BacktestEngine` interface over `run_backtest`."""

    def __init__(self, config: BacktestConfig | None = None) -> None:
        self.config = config or BacktestConfig()

    def run(
        self,
        df: pd.DataFrame,
        signals: pd.Series,
        stop_prices: pd.Series,
        target_prices: pd.Series,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """`signals` are raw (unshifted) entry flags decided on each bar's close."""
        config = BacktestConfig(**{**asdict(self.config), **kwargs})
        frame = make_signals(df.index, signals.astype(bool), stop_prices, target_prices)
        result = run_backtest(df, frame, config)
        return {"metrics": result.metrics, "equity": result.equity, "trades": result.trades}
