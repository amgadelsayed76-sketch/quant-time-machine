"""MetaTrader 5 — UAE equities data provider (DFM / ADX).

Provides historical OHLCV data for UAE stocks via MetaTrader 5 terminal.
Requires terminal64.exe running and credentials in .env:
  MT5_LOGIN, MT5_PASSWORD, MT5_SERVER

IS_PAPER = True | READ_ONLY = True
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from quant.base import DataProvider
from quant.data.exceptions import DataAvailability, DataUnavailableError
from quant.data.normalizer import normalize
from quant.models.bar import BarSeries, Timeframe

logger = logging.getLogger(__name__)

IS_PAPER = True
READ_ONLY = True

# MT5 timeframe mapping
_TF_TO_MT5: dict[str, int] = {}  # populated lazily after import

# UAE session: Sun–Thu 09:30–15:00 GST (UTC+4)
UAE_OPEN_UTC = "05:30"
UAE_CLOSE_UTC = "11:00"
UAE_CURRENCY = "AED"

# DFM/ADX symbol suffix in MT5 (broker-dependent; MetaQuotes-Demo uses plain names)
_UAE_SYMBOLS = {
    "EMPOWER": ["EMPOWER", "EMPOWER.AE", "DFM:EMPOWER"],
    "FERTIGLB": ["FERTIGLB", "FERTIGLB.AE", "ADX:FERTIGLB"],
    "ALPHADHABI": ["ALPHADHABI", "ALPHADHABI.AE", "ADX:ALPHADHABI"],
}

# Index symbol aliases confirmed by audit 2026-11-28 (MetaQuotes-Demo)
_INDEX_ALIASES: dict[str, list[str]] = {
    "NAS100":  ["USTEC", "USTECH100M", "NAS100", "NASDAQ100", "NDX", "US100"],
    "SPX500":  ["US500", "SPX500", "SP500", "#SP500", "US500Cash"],
    "US30":    ["US30", "DJ30", "DJIA", "#DJ30"],
    "DXY":     ["USDX", "DXY", "USDX.f", "DOLLARINDEX"],
}


def _get_mt5():
    """Import MetaTrader5 lazily — not installed in every environment."""
    try:
        import MetaTrader5 as mt5
        return mt5
    except ImportError:
        raise DataUnavailableError(
            "MetaTrader5 package not installed. Run: pip install MetaTrader5",
            availability=DataAvailability.NOT_IMPLEMENTED,
        )


def _tf_const(mt5, timeframe: str) -> int:
    """Map QTM timeframe string to MT5 TIMEFRAME_* constant."""
    mapping = {
        "1m": mt5.TIMEFRAME_M1,
        "5m": mt5.TIMEFRAME_M5,
        "15m": mt5.TIMEFRAME_M15,
        "30m": mt5.TIMEFRAME_M30,
        "1h": mt5.TIMEFRAME_H1,
        "4h": mt5.TIMEFRAME_H4,
        "1d": mt5.TIMEFRAME_D1,
        "1w": mt5.TIMEFRAME_W1,
        "1mo": mt5.TIMEFRAME_MN1,
    }
    if timeframe not in mapping:
        raise ValueError(f"Unsupported timeframe '{timeframe}' for MT5 provider")
    return mapping[timeframe]


class MT5Provider(DataProvider):
    """MetaTrader 5 data provider for UAE equities (DFM / ADX)."""

    name = "mt5"

    def __init__(self) -> None:
        self._connected = False
        self._login = int(os.environ.get("MT5_LOGIN", 0))
        self._password = os.environ.get("MT5_PASSWORD", "")
        self._server = os.environ.get("MT5_SERVER", "MetaQuotes-Demo")
        self._enabled = os.environ.get("MT5_ENABLED", "false").lower() == "true"

    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------

    def connect(self) -> bool:
        """Initialize MT5 terminal connection. Returns True on success."""
        if not self._enabled:
            logger.warning("MT5 provider disabled (MT5_ENABLED != true)")
            return False
        mt5 = _get_mt5()
        if self._connected:
            return True
        ok = mt5.initialize(
            login=self._login,
            password=self._password,
            server=self._server,
        )
        if not ok:
            err = mt5.last_error()
            logger.error("MT5 initialize() failed: %s", err)
            return False
        self._connected = True
        info = mt5.terminal_info()
        logger.info(
            "MT5 connected: %s | server=%s | connected=%s",
            info.name if info else "?",
            self._server,
            info.connected if info else False,
        )
        return True

    def disconnect(self) -> None:
        """Shut down MT5 connection."""
        if self._connected:
            mt5 = _get_mt5()
            mt5.shutdown()
            self._connected = False

    # ------------------------------------------------------------------
    # Symbol resolution
    # ------------------------------------------------------------------

    def _resolve_symbol(self, symbol: str) -> Optional[str]:
        """Find the MT5 symbol name for a UAE ticker."""
        mt5 = _get_mt5()
        # Try known aliases first
        candidates = _UAE_SYMBOLS.get(symbol.upper(), [symbol, f"{symbol}.AE"])
        for candidate in candidates:
            info = mt5.symbol_info(candidate)
            if info is not None:
                return info.name
        # Fallback: search by keyword
        results = mt5.symbols_get(symbol)
        if results:
            return results[0].name
        return None

    def symbol_price(self, symbol: str) -> Optional[dict]:
        """Return current bid/ask/last for a symbol. READ_ONLY."""
        if not self.connect():
            return None
        mt5 = _get_mt5()
        resolved = self._resolve_symbol(symbol)
        if not resolved:
            logger.warning("MT5: symbol '%s' not found", symbol)
            return None
        tick = mt5.symbol_info_tick(resolved)
        if tick is None:
            return None
        return {
            "symbol": symbol,
            "mt5_symbol": resolved,
            "bid": tick.bid,
            "ask": tick.ask,
            "last": tick.last,
            "time": datetime.fromtimestamp(tick.time, tz=timezone.utc).isoformat(),
            "source": "mt5",
        }

    # ------------------------------------------------------------------
    # Historical OHLCV
    # ------------------------------------------------------------------

    def get_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1d",
        bars: int = 500,
        from_date: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """
        Fetch historical OHLCV bars from MT5.

        Parameters
        ----------
        symbol : str
            UAE ticker (e.g. 'EMPOWER', 'FERTIGLB', 'ALPHADHABI')
        timeframe : str
            QTM timeframe string ('1d', '1h', '15m', …)
        bars : int
            Number of bars to fetch (most recent)
        from_date : datetime, optional
            Fetch from this date instead of using `bars`

        Returns
        -------
        pd.DataFrame
            Columns: open, high, low, close, volume, datetime (UTC index)
        """
        # Cache skipped for bar-count fetches (no fixed start/end for cache key).

        if not self.connect():
            raise DataUnavailableError(
                f"MT5 not connected — cannot fetch {symbol}",
                availability=DataAvailability.UNAVAILABLE,
            )

        mt5 = _get_mt5()
        resolved = self._resolve_symbol(symbol)
        if not resolved:
            raise DataUnavailableError(
                f"Symbol '{symbol}' not found in MT5 ({self._server})",
                availability=DataAvailability.SYMBOL_NOT_FOUND,
            )

        tf_const = _tf_const(mt5, timeframe)

        if from_date is not None:
            rates = mt5.copy_rates_from(resolved, tf_const, from_date, bars)
        else:
            rates = mt5.copy_rates_from_pos(resolved, tf_const, 0, bars)

        if rates is None or len(rates) == 0:
            raise DataUnavailableError(
                f"MT5 returned no data for {symbol} ({resolved}) tf={timeframe}",
                availability=DataAvailability.UNAVAILABLE,
            )

        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
        df = df.rename(columns={
            "time": "datetime",
            "open": "open",
            "high": "high",
            "low": "low",
            "close": "close",
            "tick_volume": "volume",
        })
        df = df.set_index("datetime")[["open", "high", "low", "close", "volume"]]

        # Validate OHLCV integrity
        df = normalize(df)

        logger.info("MT5: fetched %d bars for %s (%s)", len(df), symbol, timeframe)
        return df

    # ------------------------------------------------------------------
    # DataProvider interface
    # ------------------------------------------------------------------

    def fetch(self, symbol: str, timeframe: str, **kwargs) -> BarSeries:
        """Implements DataProvider.fetch() for QTM registry."""
        bars = kwargs.get("bars", 500)
        from_date = kwargs.get("from_date")
        df = self.get_ohlcv(symbol, timeframe, bars=bars, from_date=from_date)
        tf = Timeframe(timeframe)
        return BarSeries(symbol=symbol, timeframe=tf, data=df, source=self.name)

    def health_check(self) -> dict:
        """Return connection status for monitoring."""
        try:
            ok = self.connect()
            if ok:
                mt5 = _get_mt5()
                info = mt5.terminal_info()
                return {
                    "provider": "mt5",
                    "status": "ok",
                    "connected": info.connected if info else False,
                    "server": self._server,
                }
        except Exception as exc:
            return {"provider": "mt5", "status": "error", "error": str(exc)}
        return {"provider": "mt5", "status": "disabled"}
