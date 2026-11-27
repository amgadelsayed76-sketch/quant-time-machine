"""Data provider registry — explicit provider selection with no silent fallback.

RC5 Section 2 (2026-11-26): providers are tried in order; every failure is logged
with the provider name and reason.  DataUnavailableError is re-raised with full
context so callers always know which provider was tried and why it failed.

IS_PAPER = True | READ_ONLY = True
"""
from __future__ import annotations

import logging
from typing import Optional

from quant.base import DataProvider
from quant.config import get_markets_config
from quant.data.exceptions import DataAvailability, DataUnavailableError
from quant.models.bar import BarSeries, Timeframe

logger = logging.getLogger(__name__)


def _build_provider(name: str) -> DataProvider:
    if name == "massive":
        from quant.data.massive import MassiveProvider
        return MassiveProvider()
    if name == "alpaca":
        from quant.data.alpaca import AlpacaProvider
        return AlpacaProvider()
    if name == "adx_mcp":
        from quant.data.adx_mcp import ADXProvider
        return ADXProvider()
    raise ValueError(f"Unknown provider: '{name}'")


class DataRegistry:
    """Selects the best available provider for a symbol/market with fallback.

    Priority per market (from config/markets.yaml):
      US equities   → Massive (primary) → Alpaca (fallback)
      UAE equities  → ADX MCP
      Paper trading → Alpaca (paper mode)
    """

    def __init__(self) -> None:
        self._cfg = get_markets_config()
        self._providers: dict[str, DataProvider] = {}

    def _get_provider(self, name: str) -> DataProvider:
        if name not in self._providers:
            self._providers[name] = _build_provider(name)
        return self._providers[name]

    def _market_for_symbol(self, symbol: str) -> str:
        """Heuristic: UAE symbols typically contain periods or are short AED names."""
        uae_markers = (".AD", ".ADX", "ADNOCDIST", "FERTIGLB", "EMPOWER", "ALPHADHABI")
        if any(symbol.upper().startswith(m) or symbol.upper().endswith(m) for m in uae_markers):
            return "uae_equities"
        return "us_equities"

    def fetch(
        self,
        symbol: str,
        timeframe: Timeframe,
        start: str,
        end: str,
        market: Optional[str] = None,
    ) -> BarSeries:
        """Fetch data with explicit provider chain — no silent fallback.

        Every provider attempt is logged.  When a provider raises
        DataUnavailableError, EnvironmentError or NotImplementedError the
        fallback (if configured) is tried explicitly and the reason is logged.
        If all providers fail, DataUnavailableError is raised with full context.
        """
        market = market or self._market_for_symbol(symbol)
        mkt_cfg = self._cfg.get("markets", {}).get(market, {})

        primary  = mkt_cfg.get("provider", "alpaca")
        fallback = mkt_cfg.get("fallback")

        logger.debug("Fetching %s via %s (market=%s)", symbol, primary, market)
        last_exc: Exception | None = None

        for provider_name in filter(None, [primary, fallback]):
            try:
                provider = self._get_provider(provider_name)
                result = provider.fetch(symbol, timeframe, start, end)
                if provider_name != primary:
                    logger.info(
                        "[EXPLICIT FALLBACK] %s → %s for %s (primary %s unavailable: %s)",
                        primary, provider_name, symbol, primary, last_exc,
                    )
                return result
            except (DataUnavailableError, EnvironmentError, NotImplementedError) as exc:
                logger.warning(
                    "[DATA_UNAVAILABLE] provider=%s symbol=%s reason=%s",
                    provider_name, symbol, exc,
                )
                last_exc = exc

        raise DataUnavailableError(
            provider=primary,
            symbol=symbol,
            reason=(
                f"All providers exhausted for {symbol} ({market}). "
                f"primary={primary!r}, fallback={fallback!r}. "
                f"Last error: {last_exc}"
            ),
            availability=DataAvailability.UNAVAILABLE,
        )

    def fetch_df(
        self,
        symbol: str,
        timeframe: Timeframe,
        start: str,
        end: str,
        market: Optional[str] = None,
    ):
        return self.fetch(symbol, timeframe, start, end, market).to_dataframe()


# Module-level singleton
_registry: Optional[DataRegistry] = None


def get_registry() -> DataRegistry:
    global _registry
    if _registry is None:
        _registry = DataRegistry()
    return _registry
