"""Data-layer exceptions for explicit error reporting.

IS_PAPER = True | READ_ONLY = True
"""
from __future__ import annotations

from enum import Enum


class DataAvailability(str, Enum):
    """Explicit state for every data fetch attempt."""
    AVAILABLE      = "available"       # data returned successfully
    UNAVAILABLE    = "unavailable"     # provider known to be down / not configured
    PARTIAL        = "partial"         # some bars returned, some missing
    STALE          = "stale"           # data returned but older than expected freshness window
    NOT_IMPLEMENTED = "not_implemented" # provider stub — integration pending


class DataUnavailableError(Exception):
    """Raised when a data provider cannot return bars.

    Carries:
      - provider: which provider failed (e.g. "massive", "adx_mcp")
      - symbol:   the requested ticker
      - reason:   human-readable explanation
      - availability: DataAvailability enum value
    """

    def __init__(
        self,
        provider: str,
        symbol: str,
        reason: str,
        availability: DataAvailability = DataAvailability.UNAVAILABLE,
    ) -> None:
        self.provider = provider
        self.symbol = symbol
        self.reason = reason
        self.availability = availability
        super().__init__(
            f"[DATA_UNAVAILABLE] provider={provider!r} symbol={symbol!r} "
            f"availability={availability.value!r}: {reason}"
        )
