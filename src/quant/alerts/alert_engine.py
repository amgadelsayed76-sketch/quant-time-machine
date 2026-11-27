"""Alert Engine — Section 14: Unified Alert Orchestrator.

Combines PriceMonitor + PortfolioGuard + existing PortfolioMonitor
into a single AlertEvent stream suitable for email reporting.

IS_PAPER=True  READ_ONLY=True
RC5 — Section 14  |  No orders created, no broker actions taken.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from quant.portfolio.monitor import Alert as MonitorAlert, PortfolioMonitor
from quant.alerts.price_monitor import PriceLevel, PriceMonitor, PriceAlert
from quant.alerts.portfolio_guard import (
    GuardAlert, PortfolioGuard, ThreePartEntry,
)

logger = logging.getLogger(__name__)

IS_PAPER = True
READ_ONLY = True


@dataclass
class AlertEvent:
    """Unified alert event produced by AlertEngine."""
    source: str              # "price_monitor" | "portfolio_guard" | "portfolio_monitor"
    level: str               # "critical" | "warning" | "info"
    kind: str                # e.g. "stop", "target", "drawdown_halt", "part2_trigger"
    symbol: Optional[str]
    message: str
    fired_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @classmethod
    def from_price_alert(cls, alert: PriceAlert) -> "AlertEvent":
        level = "critical" if alert.level_type in ("stop", "support") else "info"
        return cls(
            source="price_monitor",
            level=level,
            kind=alert.level_type,
            symbol=alert.symbol,
            message=alert.label or (
                f"{alert.symbol}: السعر {alert.current_price:.4f} "
                f"{alert.direction.replace('_', ' ')} "
                f"المستوى {alert.watched_price:.4f} ({alert.level_type})"
            ),
        )

    @classmethod
    def from_guard_alert(cls, alert: GuardAlert) -> "AlertEvent":
        return cls(
            source="portfolio_guard",
            level=alert.level,
            kind=alert.kind,
            symbol=alert.symbol,
            message=alert.message,
        )

    @classmethod
    def from_monitor_alert(cls, alert: MonitorAlert) -> "AlertEvent":
        return cls(
            source="portfolio_monitor",
            level=alert.level,
            kind=alert.kind,
            symbol=alert.symbol,
            message=alert.message,
        )


class AlertEngine:
    """
    Master alert orchestrator.

    Runs PriceMonitor, PortfolioGuard, and PortfolioMonitor against
    a snapshot of current prices and portfolio state, returning a
    unified list of AlertEvents sorted by severity.

    Usage
    -----
    engine = AlertEngine()

    # Register price levels
    engine.price_monitor.add(PriceLevel("INTC", "stop", 18.50, label="INTC وقف"))
    engine.price_monitor.add(PriceLevel("NVDA", "target", 189.00, label="NVDA هدف"))

    # Register three-part entries
    engine.portfolio_guard.add_entry(ThreePartEntry("INTC", part1_price=20.00))

    # Run
    prices = {"INTC": 17.80, "NVDA": 192.00}
    events = engine.run(prices, drawdown=0.05)
    """

    def __init__(self) -> None:
        self.price_monitor = PriceMonitor()
        self.portfolio_guard = PortfolioGuard()
        self._portfolio_monitor: Optional[PortfolioMonitor] = None

    def set_portfolio_monitor(self, monitor: PortfolioMonitor) -> None:
        """Attach the existing PortfolioMonitor for integrated checks."""
        self._portfolio_monitor = monitor

    def run(
        self,
        prices: dict[str, float],
        drawdown: float = 0.0,
        peak_value: Optional[float] = None,
        positions: Optional[list] = None,
    ) -> list[AlertEvent]:
        """
        Run all alert sources and return a unified sorted event list.

        Parameters
        ----------
        prices : dict
            {symbol: current_price}
        drawdown : float
            Portfolio-level drawdown as a positive fraction (0.12 = 12%).
        peak_value : float, optional
            Portfolio peak value in USD — for display in guard messages.
        positions : list, optional
            Position list for PortfolioMonitor (if attached).

        Returns
        -------
        list[AlertEvent]
            All events, critical first.
        """
        events: list[AlertEvent] = []

        # 1. Price-level alerts
        price_alerts = self.price_monitor.check(prices)
        for pa in price_alerts:
            events.append(AlertEvent.from_price_alert(pa))

        # 2. Portfolio guard (drawdown + three-part triggers)
        guard_alerts = self.portfolio_guard.check(
            prices, drawdown=drawdown, peak_value=peak_value
        )
        for ga in guard_alerts:
            events.append(AlertEvent.from_guard_alert(ga))

        # 3. PortfolioMonitor (existing stop/target/drawdown checks)
        if self._portfolio_monitor is not None and positions is not None:
            try:
                monitor_alerts = self._portfolio_monitor.check(positions, prices)
                for ma in monitor_alerts:
                    events.append(AlertEvent.from_monitor_alert(ma))
            except Exception as exc:
                logger.warning("PortfolioMonitor check failed: %s", exc)

        # Sort: critical > warning > info
        level_order = {"critical": 0, "warning": 1, "info": 2}
        events.sort(key=lambda e: level_order.get(e.level, 9))

        logger.info("AlertEngine: %d events fired", len(events))
        return events

    def run_summary(
        self,
        prices: dict[str, float],
        drawdown: float = 0.0,
        **kwargs,
    ) -> dict:
        """Return a compact summary dict suitable for the daily report."""
        events = self.run(prices, drawdown=drawdown, **kwargs)
        return {
            "total": len(events),
            "critical": [e for e in events if e.level == "critical"],
            "warning": [e for e in events if e.level == "warning"],
            "info": [e for e in events if e.level == "info"],
            "events": events,
            "drawdown": drawdown,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }
