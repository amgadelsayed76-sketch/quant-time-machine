"""Scenario stress testing: crash, flash crash, mean reversion, trending."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Scenario:
    name: str
    returns: pd.Series


SCENARIOS = {
    "crash_2008": {"drift": -0.003, "vol": 0.04, "days": 252},
    "covid_2020": {"drift": -0.006, "vol": 0.06, "days": 60},
    "bull_2021": {"drift": 0.002, "vol": 0.015, "days": 252},
    "sideways": {"drift": 0.0, "vol": 0.01, "days": 252},
}


def generate_scenario(
    name: str,
    initial_capital: float = 10_000.0,
    seed: int | None = None,
) -> pd.Series:
    """Generate a daily return series for a named scenario."""
    if name not in SCENARIOS:
        raise ValueError(f"Unknown scenario '{name}'. Available: {list(SCENARIOS)}")
    params = SCENARIOS[name]
    rng = np.random.default_rng(seed)
    days = params["days"]
    returns = rng.normal(params["drift"], params["vol"], days)
    return pd.Series(returns, name=name)


def run_all(
    strategy_returns: pd.Series,
    initial_capital: float = 10_000.0,
) -> pd.DataFrame:
    """Apply each scenario's return distribution to strategy trade sizing."""
    results = {}
    for name in SCENARIOS:
        scenario_ret = generate_scenario(name)
        # Blend: strategy signal direction with scenario magnitude
        blended = strategy_returns.values * np.sign(scenario_ret.values[: len(strategy_returns)])
        equity = initial_capital * (1 + blended).cumprod()
        results[name] = equity
    return pd.DataFrame(results)
