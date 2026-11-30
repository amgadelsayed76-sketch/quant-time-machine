"""YFinance adapter — the ONLY place in the platform that imports yfinance.

All other modules must fetch market data through this adapter or through
FallbackChain so that yfinance is never imported directly elsewhere.

Features
--------
- Retry with exponential backoff + jitter on network errors, HTTP 5xx, and
  rate-limit responses.
- Thread-safe token-bucket rate limiter (default 2 req/s).
- TTL cache via quant.data.cache (Parquet-based, keyed by symbol+interval+range).
- Canonical output: UTC-indexed DataFrame with lowercase OHLCV column names,
  sorted ascending, no duplicates.
- Raises DataRateLimitError on HTTP 429, DataUnavailableError on permanent
  failures, DataQualityError when output fails basic sanity checks.

IS_PAPER = True | READ_ONLY = True
"""
from __future__ import annotations

import logging
import random
import threading
import time
from typing import TYPE_CHECKING

import pandas as pd

from quant.data import cache as _cache
from quant.data.exceptions import (
    DataQualityError,
    DataRateLimitError,
    DataUnavailableError,
)

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

# ── Canonical column names ─────────────────────────────────────────────────────
OHLCV_COLS = ["open", "high", "low", "close", "volume"]

# ── Retry configuration ────────────────────────────────────────────────────────
_DEFAULT_MAX_RETRIES = 3
_DEFAULT_BASE_DELAY = 1.0   # seconds
_DEFAULT_MAX_DELAY = 30.0   # seconds
_DEFAULT_JITTER = 0.5       # fraction of delay to randomise

# ── Rate limiter (token bucket) ────────────────────────────────────────────────
_DEFAULT_RATE_LIMIT = 2.0   # max requests per second


class _TokenBucket:
    """Thread-safe token bucket for rate limiting."""

    def __init__(self, rate: float) -> None:
        self._rate = rate          # tokens added per second
        self._tokens = rate        # start full
        self._last = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        """Block until a token is available."""
        while True:
            with self._lock:
                now = time.monotonic()
                elapsed = now - self._last
                self._tokens = min(self._rate, self._tokens + elapsed * self._rate)
                self._last = now
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return
                wait = (1.0 - self._tokens) / self._rate
            time.sleep(wait)


class YFinanceProvider:
    """Thin adapter over ``yfinance`` with retry, rate-limiting and caching.

    Parameters
    ----------
    rate_limit:
        Maximum requests per second (default 2.0).
    max_retries:
        How many times to retry transient failures (default 3).
    ttl_seconds:
        Cache TTL in seconds (default 3600 = 1 h).  Pass 0 to disable cache.
    """

    name: str = "yfinance"

    def __init__(
        self,
        rate_limit: float = _DEFAULT_RATE_LIMIT,
        max_retries: int = _DEFAULT_MAX_RETRIES,
        ttl_seconds: int = 3600,
    ) -> None:
        self._bucket = _TokenBucket(rate_limit)
        self._max_retries = max_retries
        self._ttl = ttl_seconds

    # ── Public API ─────────────────────────────────────────────────────────────

    def fetch_ohlcv(
        self,
        symbol: str,
        interval: str = "1d",
        start: str | None = None,
        end: str | None = None,
        period: str | None = None,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """Return a canonical OHLCV DataFrame for *symbol*.

        Parameters
        ----------
        symbol:
            Ticker string accepted by yfinance (e.g. ``"NVDA"``, ``"DX-Y.NYB"``).
        interval:
            yfinance interval string (``"1d"``, ``"1h"``, ``"5m"``, …).
        start / end:
            ISO date strings.  Mutually exclusive with *period*.
        period:
            yfinance period string (``"2y"``, ``"60d"``, …).
        force_refresh:
            Bypass the cache and fetch fresh data.

        Returns
        -------
        pd.DataFrame
            UTC-indexed, columns=[open, high, low, close, volume], sorted asc.

        Raises
        ------
        DataUnavailableError
            If all retries are exhausted or yfinance is not installed.
        DataRateLimitError
            If the upstream returns HTTP 429.
        DataQualityError
            If the returned frame is empty after canonicalisation.
        """
        cache_key_start = start or period or "default"
        cache_key_end = end or "now"

        if not force_refresh and self._ttl > 0:
            cached = _cache.read(
                symbol, interval, cache_key_start, cache_key_end,
                source=self.name, ttl_seconds=self._ttl,
            )
            if cached is not None:
                logger.debug("Cache hit: %s %s", symbol, interval)
                return cached

        df = self._fetch_with_retry(symbol, interval, start, end, period)
        df = self._canonicalise(df, symbol)

        if df.empty:
            raise DataQualityError(
                provider=self.name,
                symbol=symbol,
                violations=["fetched frame is empty after canonicalisation"],
            )

        if self._ttl > 0:
            _cache.write(df, symbol, interval, cache_key_start, cache_key_end,
                         source=self.name)
        return df

    def fetch_macro_series(
        self,
        ticker: str,
        interval: str = "1d",
        period: str = "2y",
        column: str = "close",
        force_refresh: bool = False,
    ) -> pd.Series:
        """Return a single price series for a macro ticker (DXY, VIX, Oil, …).

        Returns
        -------
        pd.Series
            UTC-indexed, name=ticker.
        """
        df = self.fetch_ohlcv(
            ticker, interval=interval, period=period,
            force_refresh=force_refresh,
        )
        if column not in df.columns:
            available = list(df.columns)
            raise DataQualityError(
                provider=self.name,
                symbol=ticker,
                violations=[f"column {column!r} not in {available}"],
            )
        series = df[column].rename(ticker)
        return series

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _fetch_with_retry(
        self,
        symbol: str,
        interval: str,
        start: str | None,
        end: str | None,
        period: str | None,
    ) -> pd.DataFrame:
        """Call yfinance with retry and rate-limit logic."""
        try:
            import yfinance as yf  # isolated import
        except ImportError as exc:
            raise DataUnavailableError(
                provider=self.name,
                symbol=symbol,
                reason="yfinance is not installed",
            ) from exc

        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                self._bucket.acquire()
                kwargs: dict = {
                    "progress": False,
                    "auto_adjust": True,
                    "interval": interval,
                }
                if period:
                    kwargs["period"] = period
                else:
                    if start:
                        kwargs["start"] = start
                    if end:
                        kwargs["end"] = end

                raw = yf.download(symbol, **kwargs)

                # yfinance returns empty on 429-equivalent throttle or bad symbol
                if raw is None or (hasattr(raw, "empty") and raw.empty):
                    logger.warning(
                        "[%s] attempt %d/%d: empty response for %s",
                        self.name, attempt + 1, self._max_retries + 1, symbol,
                    )
                    last_exc = DataUnavailableError(
                        provider=self.name,
                        symbol=symbol,
                        reason="empty response from yfinance",
                    )
                    self._backoff(attempt)
                    continue

                return raw  # type: ignore[return-value]

            except Exception as exc:  # noqa: BLE001
                msg = str(exc).lower()
                if "429" in msg or "rate limit" in msg or "too many requests" in msg:
                    raise DataRateLimitError(
                        provider=self.name, symbol=symbol
                    ) from exc
                logger.warning(
                    "[%s] attempt %d/%d failed for %s: %s",
                    self.name, attempt + 1, self._max_retries + 1, symbol, exc,
                )
                last_exc = exc
                if attempt < self._max_retries:
                    self._backoff(attempt)

        raise DataUnavailableError(
            provider=self.name,
            symbol=symbol,
            reason=f"all {self._max_retries + 1} attempts failed; last: {last_exc}",
        ) from last_exc

    @staticmethod
    def _backoff(attempt: int) -> None:
        """Exponential backoff with jitter."""
        delay = min(
            _DEFAULT_BASE_DELAY * (2 ** attempt),
            _DEFAULT_MAX_DELAY,
        )
        jitter = delay * _DEFAULT_JITTER * random.random()
        time.sleep(delay + jitter)

    @staticmethod
    def _canonicalise(raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Normalise yfinance output to canonical OHLCV format.

        - Flatten MultiIndex columns (yfinance v0.2+)
        - Rename columns to lowercase
        - Convert index to UTC DatetimeIndex
        - Drop rows with any NaN in OHLCV
        - Drop duplicate timestamps (keep last)
        - Sort ascending
        """
        df = raw.copy()

        # Flatten MultiIndex (yfinance ≥ 0.2 returns (field, ticker) columns)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        # Lowercase column names
        df.columns = [str(c).lower() for c in df.columns]

        # Accept common yfinance column aliases
        rename_map: dict[str, str] = {
            "adj close": "close",
            "adj_close": "close",
        }
        df = df.rename(columns=rename_map)

        # Keep only OHLCV
        present = [c for c in OHLCV_COLS if c in df.columns]
        df = df[present].copy()

        # Ensure UTC DatetimeIndex
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index, utc=True)
        elif df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        else:
            df.index = df.index.tz_convert("UTC")
        df.index.name = "timestamp"

        # Drop NaN rows in OHLCV, deduplicate, sort
        ohlcv_present = [c for c in OHLCV_COLS if c in df.columns]
        df = df.dropna(subset=ohlcv_present)
        df = df[~df.index.duplicated(keep="last")]
        df = df.sort_index()

        logger.debug(
            "YFinanceProvider._canonicalise: %s → %d rows, %s to %s",
            symbol, len(df),
            df.index[0].date() if len(df) else "N/A",
            df.index[-1].date() if len(df) else "N/A",
        )
        return df
