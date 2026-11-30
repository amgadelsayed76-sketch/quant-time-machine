"""ADX MCP — Abu Dhabi Securities Exchange data provider.

STATUS: Integration stub. Raises DataUnavailableError (NOT_IMPLEMENTED) on all fetches.
UAE prices come from IBKR / TradingView in chat and from verified CSV files in data/raw.

IS_PAPER = True | READ_ONLY = True
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

import pandas as pd
import requests

from quant.base import DataProvider
from quant.config import get_settings
from quant.data import cache as cache_layer
from quant.data.exceptions import DataAvailability, DataUnavailableError
from quant.data.normalizer import normalize
from quant.models.bar import BarSeries, Timeframe

logger = logging.getLogger(__name__)

_TF_MAP = {
    "1d": "daily",
    "1h": "hourly",
    "1w": "weekly",
}

# ADX session: Sun–Thu 09:30–15:00 GST (UTC+4)
ADX_OPEN_UTC = "05:30"
ADX_CLOSE_UTC = "11:00"
ADX_CURRENCY = "AED"


class ADXProvider(DataProvider):
    """ADX MCP connector for UAE equities (Abu Dhabi Securities Exchange)."""

    name = "adx_mcp"

    def __init__(self, ttl_seconds: int = 3600) -> None:
        s = get_settings()
        self._api_key = s.adx_api_key
        self._ttl = ttl_seconds
        self._session = requests.Session()
        if self._api_key:
            self._session.headers.update({"Authorization": f"Bearer {self._api_key}"})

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

        df = self._fetch_from_mcp(symbol, tf, start, end)
        df = normalize(df)
        cache_layer.write(df, symbol, tf, start, end, self.name)
        return BarSeries.from_dataframe(df, symbol, timeframe, source=self.name)

    def _fetch_from_mcp(
        self, symbol: str, timeframe: str, start: str, end: str
    ) -> pd.DataFrame:
        """ADX MCP connector — integration stub.

        Replace this with the actual MCP connector call once the ADX MCP server
        is connected and authenticated.
        """
        raise DataUnavailableError(
            provider=self.name,
            symbol=symbol,
            reason=(
                "ADX MCP connector integration is pending (stub). "
                "UAE prices come from IBKR / TradingView in chat, or from verified "
                "CSV files in data/raw/. To activate: connect the ADX MCP server via "
                "Claude's MCP settings, set ADX_API_KEY in .env, and implement this method."
            ),
            availability=DataAvailability.NOT_IMPLEMENTED,
        )

    def get_market_summary(self) -> dict[str, Any]:
        raise DataUnavailableError(
            provider=self.name,
            symbol="ADX_INDEX",
            reason="ADX MCP connector pending — get_market_summary not implemented.",
            availability=DataAvailability.NOT_IMPLEMENTED,
        )

    def search_securities(self, query: str) -> list[dict[str, Any]]:
        raise DataUnavailableError(
            provider=self.name,
            symbol=query,
            reason="ADX MCP connector pending — search_securities not implemented.",
            availability=DataAvailability.NOT_IMPLEMENTED,
        )

    @staticmethod
    def is_session_open(now: "datetime | None" = None) -> bool:
        """Check if the ADX/DFM session is open: Monday-Friday, 09:30-15:00 UAE time (GST, UTC+4).

        FIX 2026-11-15 (audit MP-004 / QTM-008): the old rule said Sunday-Thursday, which contradicts the
        user's confirmed market hours (config `uae_market`: Mon-Fri 09:30-15:00) and the project's own
        market_open_guard (Saturday and Sunday closed). `now` can be passed for testing.
        UAE public holidays are not modelled (no calendar on this machine).
        """
        from datetime import datetime, timezone, timedelta
        gst = timezone(timedelta(hours=4))
        now = now.astimezone(gst) if now is not None else datetime.now(gst)
        is_weekday = now.weekday() in (0, 1, 2, 3, 4)  # Mon=0 … Fri=4
        open_time = now.replace(hour=9, minute=30, second=0, microsecond=0)
        close_time = now.replace(hour=15, minute=0, second=0, microsecond=0)
        return is_weekday and open_time <= now <= close_time
