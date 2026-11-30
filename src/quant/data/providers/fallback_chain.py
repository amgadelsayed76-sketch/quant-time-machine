"""FallbackChain — ordered list of data-provider adapters with explicit fallback.

Usage
-----
    from quant.data.providers import FallbackChain, YFinanceProvider

    chain = FallbackChain([YFinanceProvider()])
    df = chain.fetch_ohlcv("NVDA", interval="1d", period="2y")

If the primary provider raises DataProviderError the next provider in the
chain is tried.  Every failure is logged with the provider name and reason.
If all providers fail, DataUnavailableError is raised with the full context.

IS_PAPER = True | READ_ONLY = True
"""
from __future__ import annotations

import logging
from typing import Protocol, runtime_checkable

import pandas as pd

from quant.data.exceptions import DataProviderError, DataUnavailableError

logger = logging.getLogger(__name__)


@runtime_checkable
class OHLCVProvider(Protocol):
    """Structural protocol for providers that supply OHLCV data."""

    name: str

    def fetch_ohlcv(
        self,
        symbol: str,
        interval: str,
        start: str | None,
        end: str | None,
        period: str | None,
        force_refresh: bool,
    ) -> pd.DataFrame: ...


class FallbackChain:
    """Try providers in order; fall back on DataProviderError.

    Parameters
    ----------
    providers:
        Ordered list of provider instances.  Must have ``name`` attribute and
        ``fetch_ohlcv()`` / ``fetch_macro_series()`` methods.
    """

    def __init__(self, providers: list) -> None:
        if not providers:
            raise ValueError("FallbackChain requires at least one provider")
        self._providers = providers

    @property
    def name(self) -> str:
        return "fallback_chain[" + ",".join(p.name for p in self._providers) + "]"

    def fetch_ohlcv(
        self,
        symbol: str,
        interval: str = "1d",
        start: str | None = None,
        end: str | None = None,
        period: str | None = None,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """Fetch OHLCV, trying each provider in order."""
        errors: list[str] = []
        for provider in self._providers:
            try:
                df = provider.fetch_ohlcv(
                    symbol=symbol,
                    interval=interval,
                    start=start,
                    end=end,
                    period=period,
                    force_refresh=force_refresh,
                )
                if provider is not self._providers[0]:
                    logger.info(
                        "[FALLBACK] %s used for %s (primary failed)",
                        provider.name, symbol,
                    )
                return df
            except DataProviderError as exc:
                logger.warning(
                    "[CHAIN] provider=%s symbol=%s failed: %s",
                    provider.name, symbol, exc,
                )
                errors.append(f"{provider.name}: {exc}")

        raise DataUnavailableError(
            provider=self.name,
            symbol=symbol,
            reason="All providers in chain failed. " + " | ".join(errors),
        )

    def fetch_macro_series(
        self,
        ticker: str,
        interval: str = "1d",
        period: str = "2y",
        column: str = "close",
        force_refresh: bool = False,
    ) -> pd.Series:
        """Fetch a macro series, trying each provider in order."""
        errors: list[str] = []
        for provider in self._providers:
            try:
                fetch_fn = getattr(provider, "fetch_macro_series", None)
                if fetch_fn is None:
                    continue
                series = fetch_fn(
                    ticker=ticker,
                    interval=interval,
                    period=period,
                    column=column,
                    force_refresh=force_refresh,
                )
                return series  # type: ignore[return-value]
            except DataProviderError as exc:
                logger.warning(
                    "[CHAIN] provider=%s ticker=%s macro failed: %s",
                    provider.name, ticker, exc,
                )
                errors.append(f"{provider.name}: {exc}")

        raise DataUnavailableError(
            provider=self.name,
            symbol=ticker,
            reason="All providers in chain failed for macro. " + " | ".join(errors),
        )
