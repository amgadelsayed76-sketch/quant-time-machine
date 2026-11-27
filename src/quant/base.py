"""Abstract base classes for every engine in the system."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import pandas as pd

from quant.models.bar import BarSeries, Timeframe
from quant.models.simulation import SimConfig, SimResult


class DataProvider(ABC):
    """Base class for all data providers (Massive, Alpaca, ADX MCP…)."""
    name: str = "base"

    @abstractmethod
    def fetch(
        self,
        symbol: str,
        timeframe: Timeframe,
        start: str,
        end: str,
    ) -> BarSeries:
        """Fetch OHLCV data and return a validated BarSeries."""

    def fetch_df(
        self,
        symbol: str,
        timeframe: Timeframe,
        start: str,
        end: str,
    ) -> pd.DataFrame:
        return self.fetch(symbol, timeframe, start, end).to_dataframe()


class IndicatorEngine(ABC):
    """Base class for indicator computation engines."""

    @abstractmethod
    def compute(self, df: pd.DataFrame, **params: Any) -> pd.DataFrame:
        """Add indicator columns to df and return it."""


class SmartMoneyEngine(ABC):
    """Base class for smart money concept detectors."""

    @abstractmethod
    def detect(self, df: pd.DataFrame, **params: Any) -> dict[str, Any]:
        """Detect SMC features; return a dict of results."""


class SimulationEngine(ABC):
    """Base class for Monte Carlo / bootstrap simulation engines."""

    @abstractmethod
    def run(self, returns: pd.Series, config: SimConfig) -> SimResult:
        """Run a simulation and return a fully-populated SimResult."""


class BacktestEngine(ABC):
    """Base class for backtesting engines."""

    @abstractmethod
    def run(
        self,
        df: pd.DataFrame,
        signals: pd.Series,
        stop_prices: pd.Series,
        target_prices: pd.Series,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run a backtest and return metrics + equity curve."""
