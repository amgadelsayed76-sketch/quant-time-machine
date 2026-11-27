"""Market Data Health Monitor — RC5 Section 3.

Tracks the connection state of every configured data provider in real time.
States: CONNECTED / DEGRADED / DISCONNECTED / STALE_DATA / DATA_UNAVAILABLE.

IS_PAPER = True | READ_ONLY = True
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

logger = logging.getLogger(__name__)


class ProviderHealth(str, Enum):
    CONNECTED       = "CONNECTED"        # last probe returned data within freshness window
    DEGRADED        = "DEGRADED"         # last probe succeeded but latency > threshold
    DISCONNECTED    = "DISCONNECTED"     # last probe raised a connection/auth error
    STALE_DATA      = "STALE_DATA"       # probe returned data older than freshness window
    DATA_UNAVAILABLE = "DATA_UNAVAILABLE" # provider known to be unavailable (stub / NXDOMAIN)
    UNKNOWN         = "UNKNOWN"          # never probed


@dataclass
class ProviderStatus:
    name: str
    health: ProviderHealth = ProviderHealth.UNKNOWN
    last_probe_at: Optional[float] = None   # time.monotonic()
    latency_ms: Optional[float] = None
    last_error: Optional[str] = None
    available_symbols: int = 0
    cache_entries: int = 0
    note: str = ""

    def age_seconds(self) -> Optional[float]:
        if self.last_probe_at is None:
            return None
        return time.monotonic() - self.last_probe_at

    def to_dict(self) -> dict:
        return {
            "provider":          self.name,
            "health":            self.health.value,
            "last_probe_age_s":  round(self.age_seconds() or 0, 1),
            "latency_ms":        self.latency_ms,
            "available_symbols": self.available_symbols,
            "cache_entries":     self.cache_entries,
            "last_error":        self.last_error,
            "note":              self.note,
        }


class MarketDataHealthMonitor:
    """Lightweight health monitor for all configured data providers.

    Probes each provider by attempting a minimal operation and records the
    result.  All probes are read-only; nothing writes data or places orders.

    Usage::

        monitor = MarketDataHealthMonitor()
        monitor.probe_all()
        report = monitor.report()
    """

    # Latency threshold (ms) above which a provider is DEGRADED, not CONNECTED
    LATENCY_DEGRADED_MS = 3_000

    # Maximum age of a probe result before the status flips to UNKNOWN on the
    # next report() call (does not trigger a new probe automatically)
    MAX_STATUS_AGE_S = 300

    def __init__(self) -> None:
        self._statuses: dict[str, ProviderStatus] = {}
        self._init_known_providers()

    # ── Initialisation ────────────────────────────────────────────────────────

    def _init_known_providers(self) -> None:
        """Pre-populate statuses for providers that are known to be unavailable
        without needing a network probe."""
        from quant.data.exceptions import DataAvailability

        # Massive: NXDOMAIN — mark immediately
        self._statuses["massive"] = ProviderStatus(
            name="massive",
            health=ProviderHealth.DATA_UNAVAILABLE,
            last_probe_at=time.monotonic(),
            note="api.massivedata.io does not resolve in DNS (QTM-001). "
                 "Use Alpaca for US equities.",
        )

        # ADX MCP: stub — mark immediately
        self._statuses["adx_mcp"] = ProviderStatus(
            name="adx_mcp",
            health=ProviderHealth.DATA_UNAVAILABLE,
            last_probe_at=time.monotonic(),
            note="ADX MCP connector is a stub (QTM-003). "
                 "UAE data comes from IBKR / TradingView / data/raw CSVs.",
        )

    # ── Probes ────────────────────────────────────────────────────────────────

    def probe_alpaca(self) -> ProviderStatus:
        """Probe Alpaca by checking API-key configuration (no network call)."""
        t0 = time.monotonic()
        status = ProviderStatus(name="alpaca", last_probe_at=t0)
        try:
            from quant.config import get_settings
            s = get_settings()
            if not s.alpaca_api_key or not s.alpaca_secret_key:
                status.health = ProviderHealth.DISCONNECTED
                status.last_error = "ALPACA_API_KEY or ALPACA_SECRET_KEY not set in .env"
            else:
                status.health = ProviderHealth.CONNECTED
                status.note = "Keys present — network not probed (read-only health check)"
        except Exception as exc:
            status.health = ProviderHealth.DISCONNECTED
            status.last_error = str(exc)
        status.latency_ms = round((time.monotonic() - t0) * 1000, 1)
        self._statuses["alpaca"] = status
        logger.debug("health probe alpaca → %s", status.health.value)
        return status

    def probe_yahoo(self) -> ProviderStatus:
        """Probe Yahoo Finance by fetching a minimal price quote."""
        import urllib.request, json
        t0 = time.monotonic()
        status = ProviderStatus(name="yahoo", last_probe_at=t0)
        try:
            url = "https://query2.finance.yahoo.com/v8/finance/chart/AAPL?interval=1d&range=1d"
            req = urllib.request.Request(url, headers={"User-Agent": "qtm-health/1.0"})
            resp = urllib.request.urlopen(req, timeout=10)
            data = json.loads(resp.read())
            result = data.get("chart", {}).get("result")
            elapsed = (time.monotonic() - t0) * 1000
            if result:
                status.health = (
                    ProviderHealth.DEGRADED if elapsed > self.LATENCY_DEGRADED_MS
                    else ProviderHealth.CONNECTED
                )
                status.latency_ms = round(elapsed, 1)
                status.available_symbols = 1  # minimal probe
            else:
                status.health = ProviderHealth.STALE_DATA
                status.last_error = "Yahoo returned no chart result"
        except Exception as exc:
            status.health = ProviderHealth.DISCONNECTED
            status.last_error = str(exc)[:200]
            status.latency_ms = round((time.monotonic() - t0) * 1000, 1)
        self._statuses["yahoo"] = status
        logger.debug("health probe yahoo → %s", status.health.value)
        return status

    def probe_local_csv(self) -> ProviderStatus:
        """Check that the data/raw CSV directory exists and contains files."""
        from pathlib import Path
        t0 = time.monotonic()
        status = ProviderStatus(name="local_csv", last_probe_at=t0)
        try:
            raw_dir = Path(__file__).resolve().parents[4] / "data" / "raw"
            if not raw_dir.exists():
                status.health = ProviderHealth.DISCONNECTED
                status.last_error = f"data/raw not found at {raw_dir}"
            else:
                csv_files = list(raw_dir.glob("*.csv"))
                status.available_symbols = len(csv_files)
                status.health = (
                    ProviderHealth.CONNECTED if csv_files
                    else ProviderHealth.DEGRADED
                )
                if not csv_files:
                    status.note = "data/raw exists but contains no CSV files"
        except Exception as exc:
            status.health = ProviderHealth.DISCONNECTED
            status.last_error = str(exc)
        status.latency_ms = round((time.monotonic() - t0) * 1000, 1)
        self._statuses["local_csv"] = status
        logger.debug("health probe local_csv → %s", status.health.value)
        return status

    # ── Aggregate ─────────────────────────────────────────────────────────────

    def probe_all(self, skip_network: bool = False) -> dict[str, ProviderStatus]:
        """Probe all active providers.  Set skip_network=True in unit tests."""
        self.probe_alpaca()
        if not skip_network:
            self.probe_yahoo()
        self.probe_local_csv()
        return dict(self._statuses)

    def report(self) -> dict:
        """Return a snapshot of all provider statuses as a plain dict."""
        entries = []
        overall = ProviderHealth.CONNECTED

        for status in self._statuses.values():
            age = status.age_seconds()
            if age is not None and age > self.MAX_STATUS_AGE_S:
                status.health = ProviderHealth.UNKNOWN

            entries.append(status.to_dict())

            # Downgrade overall health to the worst active provider
            # (DATA_UNAVAILABLE / UNKNOWN for known stubs does not degrade overall)
            if status.health in (
                ProviderHealth.DISCONNECTED, ProviderHealth.STALE_DATA
            ):
                overall = ProviderHealth.DISCONNECTED
            elif status.health == ProviderHealth.DEGRADED and overall == ProviderHealth.CONNECTED:
                overall = ProviderHealth.DEGRADED

        return {
            "overall_health": overall.value,
            "providers":      entries,
            "as_of":          time.time(),
        }

    def get_status(self, provider: str) -> Optional[ProviderStatus]:
        return self._statuses.get(provider)


# Module-level singleton
_monitor: Optional[MarketDataHealthMonitor] = None


def get_monitor() -> MarketDataHealthMonitor:
    global _monitor
    if _monitor is None:
        _monitor = MarketDataHealthMonitor()
    return _monitor
