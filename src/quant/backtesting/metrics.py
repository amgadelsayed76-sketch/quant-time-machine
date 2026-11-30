"""Backtest performance metrics.

IS_PAPER = True | READ_ONLY = True
Annualisation assumption: periods_per_year=252 (daily bars) unless overridden.
Risk-Free Rate: 0.0 (conservative; Sharpe/Sortino are gross-of-risk-free).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_TRADES_FOR_SIGNIFICANCE = 30


class InsufficientTradesWarning(UserWarning):
    """QTM-012: backtest produced fewer than MIN_TRADES_FOR_SIGNIFICANCE trades.

    Raised by run_backtest() when a strategy generates too few trades for
    statistically meaningful metrics.  Callers that intentionally work with
    short datasets (unit tests, walk-forward sub-windows) may suppress this
    specific class without hiding other UserWarnings.
    """


# ── Standalone metrics (also used externally) ─────────────────────────────────

def calmar_ratio(equity: pd.Series, periods_per_year: int = 252) -> float:
    """Calmar Ratio = CAGR / |Max Drawdown|.

    Returns 0.0 when max drawdown is zero (no losses) and inf is avoided.
    A higher Calmar means better risk-adjusted return relative to worst drawdown.
    Annualisation assumption: periods_per_year (default 252 = daily bars).
    """
    if len(equity) < 2:
        return 0.0
    total_return = float(equity.iloc[-1] / equity.iloc[0] - 1)
    years = _years(equity, periods_per_year)
    growth = 1 + total_return
    cagr = growth ** (1 / years) - 1 if years > 0 and growth > 0 else 0.0
    drawdown = equity / equity.cummax() - 1
    max_dd = abs(float(drawdown.min()))
    if max_dd == 0.0:
        return 0.0
    return round(cagr / max_dd, 4)


def value_at_risk(
    returns: pd.Series,
    confidence: float = 0.95,
    periods_per_year: int = 252,
) -> float:
    """Historical VaR at the given confidence level (e.g. 0.95 → 95% VaR).

    Returns the loss threshold as a positive number: "there is a (1-confidence)
    probability the daily return is worse than -VaR."
    Annualisation is NOT applied here; returns are expected as period returns
    (e.g. daily).  confidence must be in (0, 1).
    """
    if len(returns) < 2:
        return 0.0
    quantile = 1.0 - confidence
    var = float(-np.percentile(returns.dropna(), quantile * 100))
    return round(max(var, 0.0), 6)


def expected_shortfall(
    returns: pd.Series,
    confidence: float = 0.95,
) -> float:
    """Historical Expected Shortfall (CVaR / ES) at the given confidence level.

    Average of losses that exceed VaR — a coherent risk measure.
    Returns a positive number representing the expected daily loss in the tail.
    confidence must be in (0, 1).
    """
    if len(returns) < 2:
        return 0.0
    quantile = 1.0 - confidence
    cutoff = np.percentile(returns.dropna(), quantile * 100)
    tail = returns[returns <= cutoff]
    if len(tail) == 0:
        return 0.0
    es = float(-tail.mean())
    return round(max(es, 0.0), 6)


def compute_metrics(
    equity: pd.Series,
    trades: pd.DataFrame,
    periods_per_year: int = 252,
) -> dict:
    """Standard metrics from an equity curve and a trades log.

    `max_drawdown` is negative (e.g. -0.18). `trades` needs a `pnl` column;
    `pnl_r` is used for expectancy when present.
    """
    returns = equity.pct_change().dropna()
    total_return = float(equity.iloc[-1] / equity.iloc[0] - 1)

    years = _years(equity, periods_per_year)
    growth = 1 + total_return
    cagr = growth ** (1 / years) - 1 if years > 0 and growth > 0 else 0.0

    std = returns.std()
    sharpe = float(returns.mean() / std * np.sqrt(periods_per_year)) if std > 0 else 0.0

    downside = np.sqrt((returns.clip(upper=0) ** 2).mean()) if len(returns) else 0.0
    if downside > 0:
        sortino = float(returns.mean() / downside * np.sqrt(periods_per_year))
    else:
        sortino = float("inf") if len(returns) and returns.mean() > 0 else 0.0

    drawdown = equity / equity.cummax() - 1
    max_dd = float(drawdown.min())

    n_trades = len(trades)
    pnl = trades["pnl"] if "pnl" in trades else pd.Series(dtype=float)
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    gross_profit, gross_loss = float(wins.sum()), float(-losses.sum())
    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    else:
        profit_factor = float("inf") if gross_profit > 0 else 0.0
    expectancy_r = float(trades["pnl_r"].mean()) if n_trades and "pnl_r" in trades else 0.0

    calmar = calmar_ratio(equity, periods_per_year)
    var_95  = value_at_risk(returns, confidence=0.95)
    es_95   = expected_shortfall(returns, confidence=0.95)

    return {
        "cagr": round(float(cagr), 4),
        "total_return": round(total_return, 4),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "calmar": calmar,
        "max_drawdown": round(max_dd, 4),
        "max_drawdown_days": _max_drawdown_duration(drawdown),
        "var_95": var_95,
        "es_95": es_95,
        "n_trades": n_trades,
        "win_rate": round(len(wins) / n_trades, 4) if n_trades else 0.0,
        "profit_factor": round(profit_factor, 3),
        "expectancy_r": round(expectancy_r, 3),
        "avg_win": round(float(wins.mean()), 2) if len(wins) else 0.0,
        "avg_loss": round(float(losses.mean()), 2) if len(losses) else 0.0,
        "significant": n_trades >= MIN_TRADES_FOR_SIGNIFICANCE,
    }


def _years(equity: pd.Series, periods_per_year: int) -> float:
    if isinstance(equity.index, pd.DatetimeIndex) and len(equity) > 1:
        days = (equity.index[-1] - equity.index[0]).total_seconds() / 86_400
        if days > 0:
            return days / 365.25
    return (len(equity) - 1) / periods_per_year


def _max_drawdown_duration(drawdown: pd.Series) -> int:
    """Longest run of consecutive bars spent below a previous equity peak."""
    longest = current = 0
    for underwater in (drawdown < 0).to_numpy():
        current = current + 1 if underwater else 0
        longest = max(longest, current)
    return longest
