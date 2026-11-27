"""RC5 Section 5 — Rolling Window Validation.

IS_PAPER = True | READ_ONLY = True
Splits a price series into successive train/test windows and reports
how backtest metrics vary across time.  Callers supply a strategy callable
that accepts a price Series and returns (equity: pd.Series, trades: pd.DataFrame).

Usage:
    validator = RollingWindowValidator(train_bars=252, test_bars=63, step_bars=63)
    result = validator.run(close, strategy_fn)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from quant.backtesting.metrics import compute_metrics


@dataclass
class RollingWindowResult:
    """Aggregated metrics across all out-of-sample windows."""
    n_windows: int
    # per-window rows (list of dicts from compute_metrics, one per test window)
    windows: list[dict]

    # stability — std / |mean| of key metrics across windows (lower = more stable)
    stability: dict[str, float] = field(default_factory=dict)
    # summary stats across windows for the most important metrics
    summary: dict[str, dict[str, float]] = field(default_factory=dict)

    # QTM-010 guard: set when fewer than 3 windows were produced (unreliable)
    insufficient_windows: bool = False
    # QTM-010 guard: set when any window had fewer than 30 trades (not significant)
    some_windows_not_significant: bool = False


class RollingWindowValidator:
    """Walk the price series forward in fixed steps, backtesting each test window.

    Args:
        train_bars:  number of bars given to the strategy as historical context.
                     The strategy is calibrated/warm-up on these; they are NOT
                     counted in out-of-sample metrics.
        test_bars:   number of bars per out-of-sample window (must be >= 20).
        step_bars:   how many bars to advance each iteration (default = test_bars,
                     i.e. non-overlapping windows).
        periods_per_year: passed to compute_metrics for annualisation.
    """

    MIN_TEST_BARS = 20
    MIN_WINDOWS_FOR_STABILITY = 3

    def __init__(
        self,
        train_bars: int = 252,
        test_bars: int = 63,
        step_bars: int | None = None,
        periods_per_year: int = 252,
    ) -> None:
        if test_bars < self.MIN_TEST_BARS:
            raise ValueError(f"test_bars must be >= {self.MIN_TEST_BARS}")
        self.train_bars = train_bars
        self.test_bars = test_bars
        self.step_bars = step_bars if step_bars is not None else test_bars
        self.periods_per_year = periods_per_year

    def run(
        self,
        close: pd.Series,
        strategy_fn: Callable[[pd.Series], tuple[pd.Series, pd.DataFrame]],
    ) -> RollingWindowResult:
        """Run the strategy over successive windows and return aggregated results.

        Args:
            close:       daily close price series (DatetimeIndex preferred).
            strategy_fn: callable(close_window) -> (equity, trades).
                         close_window includes train_bars + test_bars of prices;
                         the function must return only the OUT-OF-SAMPLE equity
                         and trades (i.e. from bar train_bars onward).

        Returns:
            RollingWindowResult with per-window metrics and stability scores.
        """
        close = close.dropna()
        n = len(close)
        total_needed = self.train_bars + self.test_bars

        if n < total_needed:
            raise ValueError(
                f"Need at least {total_needed} bars ({self.train_bars} train + "
                f"{self.test_bars} test); got {n}."
            )

        windows: list[dict] = []
        start = 0
        while start + total_needed <= n:
            window_close = close.iloc[start: start + total_needed]
            try:
                equity, trades = strategy_fn(window_close)
                if len(equity) >= 2:
                    m = compute_metrics(equity, trades, self.periods_per_year)
                    m["window_start"] = str(window_close.index[self.train_bars]
                                           if hasattr(window_close.index, "strftime")
                                           else start + self.train_bars)
                    m["window_end"] = str(window_close.index[-1]
                                         if hasattr(window_close.index, "strftime")
                                         else start + total_needed - 1)
                    windows.append(m)
            except Exception:
                pass
            start += self.step_bars

        insufficient = len(windows) < self.MIN_WINDOWS_FOR_STABILITY
        not_sig = any(not w.get("significant", True) for w in windows)

        stability: dict[str, float] = {}
        summary: dict[str, dict[str, float]] = {}
        key_metrics = ["cagr", "sharpe", "max_drawdown", "win_rate", "profit_factor"]
        for m in key_metrics:
            vals = np.array([w[m] for w in windows if m in w and np.isfinite(w[m])])
            if len(vals) >= 2:
                mn = float(np.mean(vals))
                std = float(np.std(vals))
                stability[m] = round(std / abs(mn), 4) if mn != 0 else float("inf")
                summary[m] = {
                    "mean": round(mn, 4),
                    "std": round(std, 4),
                    "min": round(float(vals.min()), 4),
                    "max": round(float(vals.max()), 4),
                    "p25": round(float(np.percentile(vals, 25)), 4),
                    "p75": round(float(np.percentile(vals, 75)), 4),
                }

        return RollingWindowResult(
            n_windows=len(windows),
            windows=windows,
            stability=stability,
            summary=summary,
            insufficient_windows=insufficient,
            some_windows_not_significant=not_sig,
        )
