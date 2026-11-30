"""Data-layer exceptions for explicit error reporting.

IS_PAPER = True | READ_ONLY = True

Exception hierarchy:
  DataProviderError
    ├── DataUnavailableError   (provider down, not configured)
    ├── DataRateLimitError     (HTTP 429 / rate limit hit)
    └── DataQualityError       (data returned but fails quality gate)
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


class DataProviderError(Exception):
    """Base class for all data-provider errors."""


class DataUnavailableError(DataProviderError):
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


class DataRateLimitError(DataProviderError):
    """Raised when the provider returns HTTP 429 or signals a rate limit.

    Carries retry_after_seconds when the provider supplies it.
    """

    def __init__(
        self,
        provider: str,
        symbol: str,
        retry_after_seconds: float | None = None,
    ) -> None:
        self.provider = provider
        self.symbol = symbol
        self.retry_after_seconds = retry_after_seconds
        hint = (
            f" (retry after {retry_after_seconds:.0f}s)" if retry_after_seconds else ""
        )
        super().__init__(
            f"[RATE_LIMIT] provider={provider!r} symbol={symbol!r}{hint}"
        )


class DataQualityError(DataProviderError):
    """Raised when data is returned but fails the DataQualityGate.

    Carries:
      - provider: which provider supplied the data
      - symbol:   the requested ticker
      - violations: list of human-readable failure descriptions
    """

    def __init__(
        self,
        provider: str,
        symbol: str,
        violations: list[str],
    ) -> None:
        self.provider = provider
        self.symbol = symbol
        self.violations = violations
        super().__init__(
            f"[DATA_QUALITY] provider={provider!r} symbol={symbol!r} "
            f"violations={violations!r}"
        )
