"""Price Monitor — Section 14: Alerting & Notification System.

Watches price levels for portfolio positions and watchlist entries.
Fires AlertEvents when price crosses stop / target / support thresholds.

IS_PAPER=True  READ_ONLY=True
RC5 — Section 14  |  No orders created, no broker actions taken.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)

IS_PAPER = True
READ_ONLY = True


@dataclass
class PriceLevel:
    """A named price level to watch for a symbol."""
    symbol: str
    level_type: str          # "stop" | "target" | "support" | "resistance" | "custom"
    price: float
    label: str = ""
    currency: str = "USD"
    note: str = ""


@dataclass
class PriceAlert:
    """Fired when price crosses or touches a watched level."""
    symbol: str
    level_type: str
    watched_price: float
    current_price: float
    direction: str           # "at_or_below" | "at_or_above"
    label: str
    currency: str
    fired_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def pct_from_level(self) -> float:
        """Distance from the watched level as a fraction."""
        if self.watched_price == 0:
            return 0.0
        return (self.current_price - self.watched_price) / self.watched_price


class PriceMonitor:
    """
    Monitors a list of PriceLevels against current prices.

    Usage
    -----
    monitor = PriceMonitor()
    monitor.add(PriceLevel("INTC", "stop", 18.50, label="INTC وقف مرجعي"))
    monitor.add(PriceLevel("NVDA", "target", 189.00, label="NVDA هدف 1"))

    prices = {"INTC": 17.90, "NVDA": 192.00}
    alerts = monitor.check(prices)
    """

    def __init__(self, near_pct: float = 0.02) -> None:
        """
        Parameters
        ----------
        near_pct : float
            Fire a "near" alert when price is within this fraction of a level.
            Default 2%.
        """
        self._levels: list[PriceLevel] = []
        self.near_pct = near_pct

    def add(self, level: PriceLevel) -> None:
        self._levels.append(level)

    def clear(self) -> None:
        self._levels.clear()

    def load_from_dict(self, levels: list[dict]) -> None:
        """Load levels from a list of dicts (e.g. from JSON config)."""
        for entry in levels:
            self.add(PriceLevel(**entry))

    def check(self, prices: dict[str, float]) -> list[PriceAlert]:
        """
        Compare current prices against watched levels.

        Parameters
        ----------
        prices : dict
            {symbol: current_price}. Missing symbols are skipped.

        Returns
        -------
        list[PriceAlert]
            All alerts that fired, most critical first.
        """
        alerts: list[PriceAlert] = []

        for lvl in self._levels:
            current = prices.get(lvl.symbol)
            if current is None:
                logger.debug("PriceMonitor: no price for %s, skipping", lvl.symbol)
                continue

            fired = False

            if lvl.level_type in ("stop", "support") and current <= lvl.price:
                alerts.append(PriceAlert(
                    symbol=lvl.symbol,
                    level_type=lvl.level_type,
                    watched_price=lvl.price,
                    current_price=current,
                    direction="at_or_below",
                    label=lvl.label,
                    currency=lvl.currency,
                ))
                fired = True

            elif lvl.level_type in ("target", "resistance") and current >= lvl.price:
                alerts.append(PriceAlert(
                    symbol=lvl.symbol,
                    level_type=lvl.level_type,
                    watched_price=lvl.price,
                    current_price=current,
                    direction="at_or_above",
                    label=lvl.label,
                    currency=lvl.currency,
                ))
                fired = True

            elif lvl.level_type == "custom":
                # Custom: fire when price is within near_pct of the level
                dist = abs(current - lvl.price) / lvl.price if lvl.price else 1
                if dist <= self.near_pct:
                    direction = "at_or_above" if current >= lvl.price else "at_or_below"
                    alerts.append(PriceAlert(
                        symbol=lvl.symbol,
                        level_type="custom",
                        watched_price=lvl.price,
                        current_price=current,
                        direction=direction,
                        label=lvl.label,
                        currency=lvl.currency,
                    ))
                    fired = True

            if not fired:
                # Near-miss check for stop/support
                if lvl.level_type in ("stop", "support"):
                    dist = (current - lvl.price) / lvl.price if lvl.price else 1
                    if 0 < dist <= self.near_pct:
                        alerts.append(PriceAlert(
                            symbol=lvl.symbol,
                            level_type=f"{lvl.level_type}_near",
                            watched_price=lvl.price,
                            current_price=current,
                            direction="approaching",
                            label=f"{lvl.label} (قريب)",
                            currency=lvl.currency,
                        ))

        # Most critical first: stop/support breaches before near-misses
        priority = {"stop": 0, "support": 1, "target": 2,
                    "resistance": 3, "stop_near": 4, "support_near": 5, "custom": 6}
        alerts.sort(key=lambda a: priority.get(a.level_type, 9))
        return alerts
