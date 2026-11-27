"""Alpaca Markets — US equities backup provider + paper trading."""
from __future__ import annotations

import logging
from typing import Any, Optional

import pandas as pd

from quant.base import DataProvider
from quant.config import get_settings
from quant.data import cache as cache_layer
from quant.data.normalizer import normalize
from quant.models.bar import BarSeries, Timeframe

logger = logging.getLogger(__name__)

_TF_TO_ALPACA = {
    "1m": ("1", "Minute"),
    "5m": ("5", "Minute"),
    "15m": ("15", "Minute"),
    "1h": ("1", "Hour"),
    "4h": ("4", "Hour"),
    "1d": ("1", "Day"),
    "1w": ("1", "Week"),
    "1mo": ("1", "Month"),
}


class AlpacaProvider(DataProvider):
    """Alpaca historical data provider — US equities and crypto."""

    name = "alpaca"

    def __init__(self, paper: bool = True, ttl_seconds: int = 3600) -> None:
        s = get_settings()
        self._api_key = s.alpaca_api_key
        self._secret = s.alpaca_secret_key
        self._base_url = s.alpaca_base_url
        self._paper = paper
        self._ttl = ttl_seconds

    def fetch(
        self,
        symbol: str,
        timeframe: Timeframe,
        start: str,
        end: str,
    ) -> BarSeries:
        tf = timeframe.value
        cached = cache_layer.read(symbol, tf, start, end, self.name, self._ttl)
        if cached is not None:
            return BarSeries.from_dataframe(cached, symbol, timeframe, source=self.name)

        df = self._fetch_from_api(symbol, tf, start, end)
        df = normalize(df)
        cache_layer.write(df, symbol, tf, start, end, self.name)
        return BarSeries.from_dataframe(df, symbol, timeframe, source=self.name)

    def _fetch_from_api(
        self, symbol: str, timeframe: str, start: str, end: str
    ) -> pd.DataFrame:
        if not self._api_key or not self._secret:
            raise EnvironmentError(
                "ALPACA_API_KEY / ALPACA_SECRET_KEY not set. Add them to .env."
            )
        try:
            from alpaca.data.historical import StockHistoricalDataClient
            from alpaca.data.requests import StockBarsRequest
            from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
        except ImportError as exc:
            raise ImportError("alpaca-py is required: pip install alpaca-py") from exc

        multiplier, unit_str = _TF_TO_ALPACA.get(timeframe, ("1", "Day"))
        unit = getattr(TimeFrameUnit, unit_str)
        tf_obj = TimeFrame(int(multiplier), unit)

        client = StockHistoricalDataClient(self._api_key, self._secret)
        req = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=tf_obj,
            start=start,
            end=end,
            adjustment="all",
        )
        raw = client.get_stock_bars(req)
        if raw is None or raw.df.empty:
            logger.warning("Alpaca returned 0 bars for %s %s", symbol, timeframe)
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

        df = raw.df.reset_index()
        df = df.rename(columns={
            "symbol": "_symbol", "trade_count": "trades",
            "vwap": "vwap",
        })
        df.columns = df.columns.str.lower()
        if "timestamp" not in df.columns and "t" in df.columns:
            df = df.rename(columns={"t": "timestamp"})
        return df

    def account_summary(self) -> dict[str, Any]:
        """Return paper/live account summary (balances, buying power)."""
        if not self._api_key:
            return {}
        try:
            from alpaca.trading.client import TradingClient
            client = TradingClient(self._api_key, self._secret, paper=self._paper)
            acct = client.get_account()
            return {
                "equity": float(acct.equity),
                "cash": float(acct.cash),
                "buying_power": float(acct.buying_power),
                "portfolio_value": float(acct.portfolio_value),
                "paper": self._paper,
            }
        except Exception as exc:
            logger.error("Alpaca account summary error: %s", exc)
            return {}

    def get_positions(self) -> list[dict[str, Any]]:
        """Return current paper/live positions."""
        if not self._api_key:
            return []
        try:
            from alpaca.trading.client import TradingClient
            client = TradingClient(self._api_key, self._secret, paper=self._paper)
            return [
                {
                    "symbol": p.symbol,
                    "qty": float(p.qty),
                    "avg_entry_price": float(p.avg_entry_price),
                    "current_price": float(p.current_price),
                    "unrealized_pl": float(p.unrealized_pl),
                    "unrealized_plpc": float(p.unrealized_plpc),
                    "market_value": float(p.market_value),
                    "side": p.side.value,
                }
                for p in client.get_all_positions()
            ]
        except Exception as exc:
            logger.error("Alpaca get_positions error: %s", exc)
            return []
