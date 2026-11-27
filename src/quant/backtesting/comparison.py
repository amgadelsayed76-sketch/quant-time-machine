"""Strategy comparison on the same data, costs and risk settings."""
from __future__ import annotations

from typing import Any

import pandas as pd

from quant.backtesting.engine import TRADE_COLUMNS, BacktestConfig, run_backtest
from quant.backtesting.metrics import compute_metrics
from quant.backtesting.strategies import StrategyFn

BENCHMARK = "buy_and_hold"


def compare_strategies(
    df: pd.DataFrame,
    strategies: dict[str, StrategyFn | tuple[StrategyFn, dict[str, Any]]],
    config: BacktestConfig | None = None,
    sort_by: str = "sharpe",
) -> pd.DataFrame:
    """One row of metrics per strategy plus a buy-and-hold benchmark, best first.

    Each value in `strategies` is a signal function or `(function, params)`.
    """
    config = config or BacktestConfig()
    rows: dict[str, dict] = {}
    for name, spec in strategies.items():
        fn, params = spec if isinstance(spec, tuple) else (spec, {})
        rows[name] = run_backtest(df, fn(df, **params), config).metrics

    hold = config.initial_capital * df["close"] / df["close"].iloc[0]
    rows[BENCHMARK] = compute_metrics(
        hold, pd.DataFrame(columns=TRADE_COLUMNS), config.periods_per_year)

    return pd.DataFrame.from_dict(rows, orient="index").sort_values(sort_by, ascending=False)
