"""Portfolio Monitoring Engine — turns the portfolio state into a list of alerts.

Alerts are plain data for the dashboard and reports. Nothing is sent to a
broker and no order or broker-side alert is ever created from here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from quant.portfolio.exposure import check_limits, group_exposure
from quant.portfolio.tracker import PortfolioTracker
from quant.risk.engine import RiskLimits

LEVELS = ("critical", "warning", "info")


@dataclass
class Alert:
    level: str          # "critical" | "warning" | "info"
    kind: str
    symbol: str | None
    message: str


class PortfolioMonitor:
    def __init__(self, limits: RiskLimits | None = None, near_pct: float = 0.03) -> None:
        self.limits = limits or RiskLimits()
        self.near_pct = near_pct

    def check(
        self,
        tracker: PortfolioTracker,
        sector_map: dict[str, str] | None = None,
        drawdown: float = 0.0,
    ) -> list[Alert]:
        """All current alerts, most severe first.

        drawdown — current portfolio drawdown as a positive fraction.
        """
        lim = self.limits
        alerts: list[Alert] = []

        if drawdown >= lim.dd_halt:
            alerts.append(Alert("critical", "drawdown_halt", None,
                                f"Portfolio drawdown {drawdown:.1%}: new entries halted"))
        elif drawdown >= lim.dd_half_size:
            alerts.append(Alert("warning", "drawdown_half_size", None,
                                f"Portfolio drawdown {drawdown:.1%}: new positions at half size"))

        for p in tracker.positions:
            if p.total_shares <= 0:
                continue
            price, stop, target = p.current_price, p.stop_price, p.target_price

            if price <= stop:
                alerts.append(Alert("critical", "stop_hit", p.symbol,
                                    f"{p.symbol} {price:.2f} is at or below the stop {stop:.2f}"))
            elif price <= stop * (1 + self.near_pct):
                alerts.append(Alert("warning", "stop_near", p.symbol,
                                    f"{p.symbol} {price:.2f} is within "
                                    f"{price / stop - 1:.1%} of the stop {stop:.2f}"))

            if price >= target:
                alerts.append(Alert("info", "target_hit", p.symbol,
                                    f"{p.symbol} {price:.2f} reached the target {target:.2f}"))
            elif price >= target * (1 - self.near_pct):
                alerts.append(Alert("info", "target_near", p.symbol,
                                    f"{p.symbol} {price:.2f} is within "
                                    f"{1 - price / target:.1%} of the target {target:.2f}"))

            if p.parts_filled < lim.entry_parts:
                last_fill = max(p.parts, key=lambda part: part.part).entry_price
                next_price = last_fill * (1 - lim.scale_in_drop_pct)
                if stop < next_price and price <= next_price:
                    alerts.append(Alert(
                        "info", "scale_in", p.symbol,
                        f"{p.symbol} {price:.2f} reached the part "
                        f"{p.parts_filled + 1} level {next_price:.2f}"))

        for breach in check_limits(tracker, sector_map,
                                   lim.max_single_position_pct, lim.max_sector_pct):
            alerts.append(Alert(
                "warning", f"{breach['kind']}_limit",
                breach["name"] if breach["kind"] == "position" else None,
                f"{breach['name']} is {breach['weight_pct']:.1f}% of the portfolio "
                f"(limit {breach['limit_pct']:.0f}%)"))

        return sorted(alerts, key=lambda a: LEVELS.index(a.level))

    def snapshot(
        self,
        tracker: PortfolioTracker,
        sector_map: dict[str, str] | None = None,
        drawdown: float = 0.0,
    ) -> dict[str, Any]:
        """Everything the dashboard needs in one call."""
        equity = tracker.equity
        alerts = self.check(tracker, sector_map, drawdown)
        return {
            "equity": equity,
            "cash": tracker.cash,
            "positions_value": tracker.positions_value,
            "unrealized_pnl": tracker.unrealized_pnl,
            "open_risk": tracker.open_risk,
            "open_risk_pct": tracker.open_risk / equity * 100 if equity else 0.0,
            "drawdown": drawdown,
            "positions": tracker.to_dataframe(),
            "by_sector": group_exposure(tracker, "sector", sector_map),
            "by_market": group_exposure(tracker, "market", sector_map),
            "by_currency": group_exposure(tracker, "currency", sector_map),
            "alerts": alerts,
            "alert_counts": {lvl: sum(a.level == lvl for a in alerts) for lvl in LEVELS},
        }
