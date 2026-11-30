"""Walk-forward validation — mandatory before any live consideration."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any

import pandas as pd

from quant.backtesting.engine import (
    TRADE_COLUMNS, BacktestConfig, BacktestResult, run_backtest,
)
from quant.backtesting.metrics import MIN_TRADES_FOR_SIGNIFICANCE, compute_metrics
from quant.backtesting.strategies import StrategyFn
from quant.config import get_validated_risk_config

MIN_OOS_BARS = 20
# A walk-forward sub-window must have at least this many bars to reach
# MIN_TRADES_FOR_SIGNIFICANCE; below this the backtest is meaningless.
_MIN_SLICE_BARS = MIN_TRADES_FOR_SIGNIFICANCE


@dataclass
class WalkForwardWindow:
    window: int
    in_sample_start: pd.Timestamp
    in_sample_end: pd.Timestamp
    out_sample_start: pd.Timestamp
    out_sample_end: pd.Timestamp
    params: dict[str, Any]
    in_sample_metrics: dict
    out_sample_metrics: dict
    enough_in_sample_trades: bool   # met min_trades when the params were picked
    overfit_warning: bool           # more than 1 tuned parameter per 10 in-sample trades


@dataclass
class WalkForwardResult:
    windows: list[WalkForwardWindow]
    oos_equity: pd.Series           # out-of-sample segments chained into one curve
    oos_trades: pd.DataFrame
    oos_metrics: dict
    objective: str
    final_oos_data: pd.DataFrame    # held-out final slice — read once, at the end

    def summary(self) -> dict[str, Any]:
        is_avg = sum(w.in_sample_metrics[self.objective] for w in self.windows) / len(self.windows)
        oos_avg = sum(w.out_sample_metrics[self.objective] for w in self.windows) / len(self.windows)
        return {
            "windows": len(self.windows),
            "objective": self.objective,
            "in_sample_avg": round(is_avg, 3),
            "out_sample_avg": round(oos_avg, 3),
            "oos_is_ratio": round(oos_avg / is_avg, 3) if is_avg > 0 else None,
            "oos_trades": self.oos_metrics["n_trades"],
            "oos_significant": self.oos_metrics["significant"],
            "oos_profitable": (self.oos_metrics["expectancy_r"] > 0
                               and self.oos_metrics["profit_factor"] > 1),
            "overfit_warnings": sum(w.overfit_warning for w in self.windows),
            **{f"oos_{k}": self.oos_metrics[k]
               for k in ("cagr", "sharpe", "sortino", "max_drawdown",
                         "win_rate", "profit_factor", "expectancy_r")},
        }


def window_bounds(
    n_bars: int, n_windows: int = 5, in_sample_pct: float = 0.70
) -> list[tuple[int, int, int]]:
    """(in_sample_start, in_sample_end, out_sample_end) positions per window.

    Windows roll forward by one out-of-sample length, so the out-of-sample
    segments are contiguous and never overlap; each window is split
    in_sample_pct / (1 - in_sample_pct).
    """
    if not 0 < in_sample_pct < 1:
        raise ValueError("in_sample_pct must be between 0 and 1")
    if in_sample_pct > 0.70:
        raise ValueError(
            f"in_sample_pct={in_sample_pct:.2f} exceeds the 70% maximum "
            "(OOS must be at least 30% of walk-forward data)"
        )
    ratio = in_sample_pct / (1 - in_sample_pct)
    oos_len = int(n_bars / (n_windows + ratio))
    is_len = int(oos_len * ratio)
    if oos_len < MIN_OOS_BARS:
        raise ValueError(
            f"not enough data: {n_bars} bars give {oos_len} out-of-sample bars "
            f"per window (need {MIN_OOS_BARS})"
        )
    bounds = []
    for w in range(n_windows):
        start = w * oos_len
        is_end = start + is_len
        oos_end = n_bars if w == n_windows - 1 else is_end + oos_len
        bounds.append((start, is_end, oos_end))
    return bounds


def walk_forward(
    df: pd.DataFrame,
    strategy: StrategyFn,
    param_grid: dict[str, list] | None = None,
    config: BacktestConfig | None = None,
    n_windows: int | None = None,
    in_sample_pct: float | None = None,
    objective: str = "expectancy_r",
    min_trades: int | None = None,
    final_oos_pct: float = 0.30,
) -> WalkForwardResult:
    """Optimise on each in-sample window, then trade the next unseen window.

    Parameters are chosen using in-sample results only. Signals are computed
    once per parameter set on the full history (strategies are causal), which
    gives every window proper indicator warm-up.

    ``final_oos_pct`` (default 30%) carves out the last fraction of the data
    as a final held-out set. Walk-forward windows run only on the remaining
    data. The held-out slice is returned in ``WalkForwardResult.final_oos_data``
    and must be read only once — at the final report stage.
    """
    if not 0.0 < final_oos_pct < 1.0:
        raise ValueError("final_oos_pct must be between 0 and 1")
    wf = get_validated_risk_config().walk_forward
    n_windows = n_windows or wf.windows
    in_sample_pct = in_sample_pct or wf.in_sample_pct
    if min_trades is None:
        min_trades = wf.min_trades_per_window
    config = config or BacktestConfig()
    param_grid = param_grid or {}

    # Carve out final held-out slice — never touched during optimisation
    n_total = len(df)
    n_final_oos = max(1, int(n_total * final_oos_pct))
    final_oos_data = df.iloc[n_total - n_final_oos:]
    df = df.iloc[:n_total - n_final_oos]

    combos = [dict(zip(param_grid, values)) for values in product(*param_grid.values())]
    signal_sets = [strategy(df, **params) for params in combos]

    def backtest(k: int, start: int, end: int) -> BacktestResult:
        slice_df = df.iloc[start:end]
        if len(slice_df) < _MIN_SLICE_BARS:
            # Slice too short to yield significant trades — return empty result
            # rather than calling run_backtest and triggering QTM-012.
            empty_trades = pd.DataFrame(columns=TRADE_COLUMNS)
            empty_equity = pd.Series(
                dtype=float,
                index=slice_df.index[:0],
                name="equity",
            )
            return BacktestResult(
                trades=empty_trades,
                equity=empty_equity,
                metrics=compute_metrics(empty_equity, empty_trades, config.periods_per_year),
                config=config,
            )
        return run_backtest(slice_df, signal_sets[k].iloc[start:end], config)

    windows: list[WalkForwardWindow] = []
    equity_parts: list[pd.Series] = []
    trade_parts: list[pd.DataFrame] = []
    capital = config.initial_capital

    for w, (start, is_end, oos_end) in enumerate(window_bounds(len(df), n_windows, in_sample_pct)):
        in_sample = [backtest(k, start, is_end).metrics for k in range(len(combos))]
        qualified = [k for k, m in enumerate(in_sample) if m["n_trades"] >= min_trades]
        pool = qualified or list(range(len(combos)))
        best = max(pool, key=lambda k: in_sample[k][objective])

        oos = backtest(best, is_end, oos_end)
        scaled = oos.equity / config.initial_capital * capital
        capital = float(scaled.iloc[-1])
        equity_parts.append(scaled)
        trade_parts.append(oos.trades)

        windows.append(WalkForwardWindow(
            window=w + 1,
            in_sample_start=df.index[start],
            in_sample_end=df.index[is_end - 1],
            out_sample_start=df.index[is_end],
            out_sample_end=df.index[oos_end - 1],
            params=combos[best],
            in_sample_metrics=in_sample[best],
            out_sample_metrics=oos.metrics,
            enough_in_sample_trades=bool(qualified),
            overfit_warning=len(param_grid) * 10 > in_sample[best]["n_trades"],
        ))

    oos_equity = pd.concat(equity_parts)
    non_empty = [t for t in trade_parts if len(t)]
    oos_trades = (pd.concat(non_empty, ignore_index=True) if non_empty
                  else pd.DataFrame(columns=TRADE_COLUMNS))
    return WalkForwardResult(
        windows=windows,
        oos_equity=oos_equity,
        oos_trades=oos_trades,
        oos_metrics=compute_metrics(oos_equity, oos_trades, config.periods_per_year),
        objective=objective,
        final_oos_data=final_oos_data,
    )
