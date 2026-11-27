"""Portfolio exposure by symbol, sector, market and currency (as % of total equity).

RC5 Section 8 additions (IS_PAPER = True | READ_ONLY = True):
  - correlation_matrix()   — pairwise Pearson correlation of daily returns
  - rolling_correlation()  — rolling window correlation between two symbols
  - stress_test()          — portfolio P&L under predefined market shocks
  - StressScenario         — dataclass describing one shock scenario
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from quant.portfolio.tracker import PortfolioTracker

UNKNOWN_SECTOR = "Unknown"

# ── Built-in stress scenarios (can be extended by the caller) ─────────────────

# Each scenario is a dict mapping sector / symbol / market to a price-change fraction.
# Keys follow the same convention as `sector_map`: use the sector name, the symbol, or
# the market tag ("US", "UAE") as appropriate.  Matching priority: symbol > sector > market.

_BUILTIN_SCENARIOS: list[dict[str, Any]] = [
    {
        "name": "2008 Financial Crisis (peak-to-trough)",
        "description": "S&P 500 −57%, financials −80%, energy −60%, tech −54%.",
        "shocks": {
            "Financial": -0.80, "Energy": -0.60, "Technology": -0.54,
            "Healthcare": -0.37, "US": -0.57,
        },
    },
    {
        "name": "COVID Crash (Feb–Mar 2020)",
        "description": "S&P 500 −34% in 33 days, travel/hospitality worst.",
        "shocks": {
            "Energy": -0.60, "Industrials": -0.40, "Consumer Discretionary": -0.40,
            "Healthcare": -0.15, "Technology": -0.28, "US": -0.34,
        },
    },
    {
        "name": "2022 Rate-Hike Bear Market",
        "description": "Fed raised rates 425 bps; growth/tech −50%, bonds −20%.",
        "shocks": {
            "Technology": -0.50, "Communication Services": -0.44,
            "Consumer Discretionary": -0.40, "Energy": +0.60,
            "Financial": -0.14, "US": -0.20,
        },
    },
    {
        "name": "Flash Crash −10%",
        "description": "Sudden broad-market drop of −10% (all sectors equal weight).",
        "shocks": {"US": -0.10, "UAE": -0.10},
    },
    {
        "name": "GCC / UAE Stress −20%",
        "description": "UAE market drops −20% while US is flat.",
        "shocks": {"UAE": -0.20},
    },
]


def exposure_table(
    tracker: PortfolioTracker, sector_map: dict[str, str] | None = None
) -> pd.DataFrame:
    """One row per position with its USD value and weight, largest first."""
    sector_map = sector_map or {}
    equity = tracker.equity
    rows = [{
        "symbol": p.symbol,
        "sector": sector_map.get(p.symbol, UNKNOWN_SECTOR),
        "market": p.market,
        "currency": p.currency,
        "value_usd": tracker.value_usd(p),
        "weight_pct": tracker.value_usd(p) / equity * 100 if equity else 0.0,
    } for p in tracker.positions]
    table = pd.DataFrame(
        rows, columns=["symbol", "sector", "market", "currency", "value_usd", "weight_pct"])
    return table.sort_values("weight_pct", ascending=False).reset_index(drop=True)


def group_exposure(
    tracker: PortfolioTracker, by: str, sector_map: dict[str, str] | None = None
) -> pd.DataFrame:
    """Exposure summed by 'sector', 'market' or 'currency', largest first."""
    if by not in ("sector", "market", "currency"):
        raise ValueError("by must be 'sector', 'market' or 'currency'")
    table = exposure_table(tracker, sector_map)
    grouped = table.groupby(by)[["value_usd", "weight_pct"]].sum()
    return grouped.sort_values("weight_pct", ascending=False)


def check_limits(
    tracker: PortfolioTracker,
    sector_map: dict[str, str] | None = None,
    max_position_pct: float = 0.10,
    max_sector_pct: float = 0.25,
) -> list[dict]:
    """Limit breaches as dicts: kind ('position' | 'sector'), name, weight_pct, limit_pct.

    Positions with no sector mapping are not counted toward any sector limit.
    """
    breaches = []
    table = exposure_table(tracker, sector_map)
    for row in table.itertuples():
        if row.weight_pct > max_position_pct * 100 + 1e-9:
            breaches.append({"kind": "position", "name": row.symbol,
                             "weight_pct": row.weight_pct, "limit_pct": max_position_pct * 100})

    sectors = table[table["sector"] != UNKNOWN_SECTOR].groupby("sector")["weight_pct"].sum()
    for sector, weight in sectors.sort_values(ascending=False).items():
        if weight > max_sector_pct * 100 + 1e-9:
            breaches.append({"kind": "sector", "name": sector,
                             "weight_pct": float(weight), "limit_pct": max_sector_pct * 100})
    return breaches


# ── RC5 Section 8: Correlation Matrix ────────────────────────────────────────

def correlation_matrix(
    prices: dict[str, pd.Series] | pd.DataFrame,
    min_periods: int = 20,
) -> pd.DataFrame:
    """Pairwise Pearson correlation of daily log-returns.

    Args:
        prices:      dict of {symbol: close_series} or a DataFrame where each
                     column is one symbol's close prices (DatetimeIndex preferred).
        min_periods: minimum overlapping observations required; pairs with fewer
                     return NaN in the matrix.

    Returns:
        Symmetric correlation DataFrame (symbols × symbols), values in [−1, 1].
        NaN where the overlap is insufficient or one series has zero variance.
    """
    if isinstance(prices, dict):
        frame = pd.DataFrame(prices)
    else:
        frame = prices.copy()

    if frame.empty or frame.shape[1] < 2:
        raise ValueError("correlation_matrix requires at least 2 symbols")

    returns = np.log(frame.ffill()).diff().iloc[1:]
    return returns.corr(method="pearson", min_periods=min_periods)


def rolling_correlation(
    series_a: pd.Series,
    series_b: pd.Series,
    window: int = 60,
    min_periods: int = 20,
) -> pd.Series:
    """Rolling Pearson correlation between two price series.

    Args:
        series_a, series_b: close price series (must have a common DatetimeIndex).
        window:             rolling window in bars.
        min_periods:        minimum observations required; produces NaN otherwise.

    Returns:
        pd.Series of rolling correlation aligned to the input index; NaN during
        warm-up and wherever overlap is insufficient.

    Raises:
        ValueError: when the two series have no common index entries.
    """
    common = series_a.index.intersection(series_b.index)
    if len(common) == 0:
        raise ValueError("series_a and series_b share no common index entries")

    ret_a = np.log(series_a.loc[common].ffill()).diff()
    ret_b = np.log(series_b.loc[common].ffill()).diff()
    return ret_a.rolling(window, min_periods=min_periods).corr(ret_b)


# ── RC5 Section 8: Stress Testing ────────────────────────────────────────────

@dataclass
class StressScenario:
    """One market stress scenario and its portfolio impact.

    Attributes:
        name:        human-readable label (e.g. "2008 Financial Crisis").
        description: narrative summary of the scenario.
        shocks:      dict mapping sector / market / symbol → price-change fraction
                     (e.g. {"Technology": -0.50, "US": -0.20}).
        pnl_usd:     estimated portfolio P&L in USD (read-only result).
        pnl_pct:     portfolio P&L as a fraction of equity (read-only result).
        position_impacts: list of per-position impact dicts (read-only result).
    """
    name: str
    description: str
    shocks: dict[str, float]
    pnl_usd: float = 0.0
    pnl_pct: float = 0.0
    position_impacts: list[dict[str, Any]] = field(default_factory=list)


def _resolve_shock(
    symbol: str,
    sector: str,
    market: str,
    shocks: dict[str, float],
) -> float:
    """Return the shock fraction for one position (priority: symbol > sector > market)."""
    if symbol in shocks:
        return shocks[symbol]
    if sector in shocks:
        return shocks[sector]
    if market in shocks:
        return shocks[market]
    return 0.0


def stress_test(
    tracker: "PortfolioTracker",
    sector_map: dict[str, str] | None = None,
    extra_scenarios: list[dict[str, Any]] | None = None,
) -> list[StressScenario]:
    """Estimate portfolio P&L under each built-in and caller-supplied stress scenario.

    Matching priority per position: symbol > sector > market.  A position with no
    matching key in a scenario is treated as unaffected (shock = 0).

    Args:
        tracker:         PortfolioTracker with live prices already applied.
        sector_map:      optional {symbol: sector_name} mapping.
        extra_scenarios: caller-supplied scenarios in the same format as
                         _BUILTIN_SCENARIOS (must have "name", "description",
                         "shocks" keys).

    Returns:
        List of StressScenario objects, one per scenario, with pnl_usd, pnl_pct
        and position_impacts filled in.  Results are READ ONLY — no positions are
        modified.
    """
    sector_map = sector_map or {}
    scenarios_raw = _BUILTIN_SCENARIOS + (extra_scenarios or [])
    table = exposure_table(tracker, sector_map)
    equity = tracker.equity

    results: list[StressScenario] = []
    for raw in scenarios_raw:
        shocks = raw["shocks"]
        total_pnl = 0.0
        impacts: list[dict[str, Any]] = []

        for row in table.itertuples():
            shock = _resolve_shock(row.symbol, row.sector, row.market, shocks)
            pos_pnl = row.value_usd * shock
            total_pnl += pos_pnl
            if shock != 0.0:
                impacts.append({
                    "symbol": row.symbol,
                    "sector": row.sector,
                    "market": row.market,
                    "shock_pct": round(shock * 100, 2),
                    "value_usd": round(row.value_usd, 2),
                    "pnl_usd": round(pos_pnl, 2),
                })

        pnl_pct = total_pnl / equity if equity else 0.0
        results.append(StressScenario(
            name=raw["name"],
            description=raw["description"],
            shocks=shocks,
            pnl_usd=round(total_pnl, 2),
            pnl_pct=round(pnl_pct, 4),
            position_impacts=sorted(impacts, key=lambda x: x["pnl_usd"]),
        ))

    return results
