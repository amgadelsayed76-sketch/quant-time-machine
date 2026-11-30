"""Pluggable data-provider adapters.

Each adapter wraps one upstream source and exposes two canonical methods:

    fetch_ohlcv(symbol, interval, start, end, force_refresh=False)
        → pd.DataFrame with UTC DatetimeIndex and columns
          [open, high, low, close, volume]

    fetch_macro_series(ticker, interval, start, end, force_refresh=False)
        → pd.Series with UTC DatetimeIndex (for DXY, VIX, Oil, etc.)

New providers implement the same signature; FallbackChain tries them in order.
"""
from quant.data.providers.yfinance_provider import YFinanceProvider
from quant.data.providers.fallback_chain import FallbackChain

__all__ = ["YFinanceProvider", "FallbackChain"]
