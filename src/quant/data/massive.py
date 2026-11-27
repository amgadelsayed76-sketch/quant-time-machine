"""Massive API — registered but unverified US equities provider.

STATUS (2026-11-15, audit QTM-001): api.massivedata.io does not resolve in DNS.
Every fetch raises DataUnavailableError immediately with availability=UNAVAILABLE.
Alpaca is the active primary for US equities (see config/markets.yaml).
Restore this provider only after a working endpoint is confirmed.

IS_PAPER = True | READ_ONLY = True
"""
from __future__ import annotations

import logging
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

# 2026-11-15 audit QTM-001: DNS does not resolve for this domain.
_MASSIVE_ENDPOINT_VERIFIED = False

_TF_MAP: dict[str, str] = {
    "1m": "1min", "5m": "5min", "15m": "15min",
    "1h": "1hour", "4h": "4hour",
    "1d": "daily", "1w": "weekly", "1mo": "monthly",
}


class MassiveProvider(DataProvider):
    """Massive API client for US equities (NYSE / NASDAQ)."""

    name = "massive"

    def __init__(self, ttl_seconds: int = 3600) -> None:
        s = get_settings()
        self._api_key = s.massive_api_key
        self._base_url = s.massive_base_url.rstrip("/")
        self._ttl = ttl_seconds
        self._session = requests.Session()
        self._session.headers.update({
            "X-API-Key": self._api_key,
            "Accept": "application/json",
        })

    # ── DataProvider interface ────────────────────────────────────────────────

    def fetch(
        self,
        symbol: str,
        timeframe: Timeframe,
        start: str,
        end: str,
    ) -> BarSeries:
        # QTM-001: endpoint unverified — fail immediately with explicit state.
        if not _MASSIVE_ENDPOINT_VERIFIED:
            raise DataUnavailableError(
                provider=self.name,
                symbol=symbol,
                reason=(
                    "Massive API endpoint (api.massivedata.io) does not resolve in DNS. "
                    "Provider is registered but unverified. Use Alpaca for US equities. "
                    "Set _MASSIVE_ENDPOINT_VERIFIED=True only after confirming a working endpoint."
                ),
                availability=DataAvailability.UNAVAILABLE,
            )

        tf = timeframe.value
        cached = cache_layer.read(symbol, tf, start, end, self.name, self._ttl)
        if cached is not None:
            return BarSeries.from_dataframe(cached, symbol, timeframe, source=self.name)

        df = self._fetch_from_api(symbol, tf, start, end)
        df = normalize(df)
        cache_layer.write(df, symbol, tf, start, end, self.name)
        return BarSeries.from_dataframe(df, symbol, timeframe, source=self.name)

    # ── Internal ─────────────────────────────────────────────────────────────

    def _fetch_from_api(
        self, symbol: str, timeframe: str, start: str, end: str
    ) -> pd.DataFrame:
        if not self._api_key:
            raise EnvironmentError(
                "MASSIVE_API_KEY is not set. Add it to .env before fetching live data."
            )

        massive_tf = _TF_MAP.get(timeframe)
        if massive_tf is None:
            raise ValueError(f"Unsupported timeframe for Massive: {timeframe}")

        url = f"{self._base_url}/v1/bars/{symbol}"
        params: dict[str, Any] = {
            "timeframe": massive_tf,
            "start": start,
            "end": end,
            "adjusted": "true",
        }

        resp = self._session.get(url, params=params, timeout=30)
        self._check_response(resp, symbol)

        payload = resp.json()
        bars = payload.get("bars") or payload.get("data") or []

        if not bars:
            logger.warning("Massive returned 0 bars for %s %s [%s → %s]", symbol, timeframe, start, end)
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

        df = pd.DataFrame(bars)
        df = self._rename_columns(df)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        return df

    def _check_response(self, resp: requests.Response, symbol: str) -> None:
        if resp.status_code == 404:
            raise ValueError(f"Symbol '{symbol}' not found on Massive API")
        if resp.status_code == 401:
            raise PermissionError("Massive API: invalid or missing API key")
        if resp.status_code == 429:
            raise RuntimeError("Massive API: rate limit exceeded — retry after 60s")
        if not resp.ok:
            raise RuntimeError(
                f"Massive API error {resp.status_code} for {symbol}: {resp.text[:200]}"
            )

    @staticmethod
    def _rename_columns(df: pd.DataFrame) -> pd.DataFrame:
        rename = {
            "t": "timestamp", "time": "timestamp",
            "o": "open", "h": "high", "l": "low", "c": "close", "v": "volume",
            "vw": "vwap",
        }
        return df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

    def search(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        """Search for symbols by name or ticker."""
        if not self._api_key:
            return []
        resp = self._session.get(
            f"{self._base_url}/v1/search",
            params={"q": query, "limit": limit},
            timeout=15,
        )
        if resp.ok:
            return resp.json().get("results", [])
        return []
