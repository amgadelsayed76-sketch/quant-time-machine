"""Quant Time Machine — backtesting package."""
from quant.backtesting.comparison import compare_strategies
from quant.backtesting.engine import (
    Backtester, BacktestConfig, BacktestResult, make_signals, run_backtest,
)
from quant.backtesting.metrics import compute_metrics
from quant.backtesting.strategies import STRATEGIES
from quant.backtesting.walk_forward import WalkForwardResult, walk_forward

__all__ = [
    "Backtester", "BacktestConfig", "BacktestResult", "make_signals", "run_backtest",
    "compute_metrics", "STRATEGIES", "compare_strategies",
    "WalkForwardResult", "walk_forward",
]
