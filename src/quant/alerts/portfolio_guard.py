"""Portfolio Guard — Section 14: Drawdown & Three-Part Entry Monitor.

Monitors portfolio-level risk rules:
  - 20% drawdown → halt new entries (critical)
  - 10% drawdown → half-size new positions (warning)
  - Three-part entry tracking: alerts when Part 2/3 trigger levels are hit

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

# Hard-coded thresholds from project rules (risk-management.md)
DD_HALT = 0.20       # portfolio drawdown → halt new entries
DD_HALF_SIZE = 0.10  # portfolio drawdown → half-size new positions
PART2_DROP = 0.20    # three-part entry: Part 2 triggers after ~20% drop
PART3_DROP = 0.20    # three-part entry: Part 3 triggers after ~20% drop from Part 2


@dataclass
class GuardAlert:
    """Alert produced by PortfolioGuard."""
    level: str          # "critical" | "warning" | "info"
    kind: str           # "drawdown_halt" | "drawdown_half_size" | "part2_trigger" | "part3_trigger"
    symbol: Optional[str]
    message: str
    fired_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class ThreePartEntry:
    """Tracks the three-part entry state for one position."""
    symbol: str
    part1_price: float
    part2_price: float = field(init=False)
    part3_price: float = field(init=False)
    part1_filled: bool = True
    part2_filled: bool = False
    part3_filled: bool = False
    currency: str = "USD"

    def __post_init__(self) -> None:
        self.part2_price = round(self.part1_price * (1 - PART2_DROP), 4)
        self.part3_price = round(self.part2_price * (1 - PART3_DROP), 4)

    @property
    def average_cost(self) -> float:
        """Average cost across filled parts."""
        total = self.part1_price
        count = 1
        if self.part2_filled:
            total += self.part2_price
            count += 1
        if self.part3_filled:
            total += self.part3_price
            count += 1
        return round(total / count, 4)


class PortfolioGuard:
    """
    Portfolio-level risk guard.

    Usage
    -----
    guard = PortfolioGuard()
    guard.add_entry(ThreePartEntry("INTC", part1_price=20.00))
    guard.add_entry(ThreePartEntry("NVDA", part1_price=120.00, part2_filled=True))

    prices = {"INTC": 15.80, "NVDA": 92.00}
    alerts = guard.check(prices, drawdown=0.12, peak_value=100_000)
    """

    def __init__(
        self,
        dd_halt: float = DD_HALT,
        dd_half_size: float = DD_HALF_SIZE,
    ) -> None:
        self.dd_halt = dd_halt
        self.dd_half_size = dd_half_size
        self._entries: list[ThreePartEntry] = []

    def add_entry(self, entry: ThreePartEntry) -> None:
        self._entries.append(entry)

    def clear_entries(self) -> None:
        self._entries.clear()

    def load_from_dict(self, entries: list[dict]) -> None:
        """Load three-part entries from dicts (e.g. from positions.json)."""
        for e in entries:
            self.add_entry(ThreePartEntry(**e))

    def check(
        self,
        prices: dict[str, float],
        drawdown: float = 0.0,
        peak_value: Optional[float] = None,
    ) -> list[GuardAlert]:
        """
        Run all guard checks.

        Parameters
        ----------
        prices : dict
            {symbol: current_price}
        drawdown : float
            Current portfolio drawdown as a positive fraction (0.12 = 12%).
        peak_value : float, optional
            Portfolio peak value in USD — used only for display in messages.

        Returns
        -------
        list[GuardAlert]
            All alerts, most severe first.
        """
        alerts: list[GuardAlert] = []

        # --- Drawdown checks ---
        if drawdown >= self.dd_halt:
            alerts.append(GuardAlert(
                level="critical",
                kind="drawdown_halt",
                symbol=None,
                message=(
                    f"⛔ انخفاض المحفظة {drawdown:.1%} — "
                    f"يتجاوز الحد {self.dd_halt:.0%}. "
                    "لا تدخلات جديدة حتى يتعافى النظام."
                ),
            ))
        elif drawdown >= self.dd_half_size:
            alerts.append(GuardAlert(
                level="warning",
                kind="drawdown_half_size",
                symbol=None,
                message=(
                    f"⚠️ انخفاض المحفظة {drawdown:.1%} — "
                    f"يتجاوز {self.dd_half_size:.0%}. "
                    "الصفقات الجديدة بنصف الحجم المعتاد."
                ),
            ))

        # --- Three-part entry checks ---
        for entry in self._entries:
            current = prices.get(entry.symbol)
            if current is None:
                continue

            # Part 2 trigger
            if not entry.part2_filled and current <= entry.part2_price:
                alerts.append(GuardAlert(
                    level="info",
                    kind="part2_trigger",
                    symbol=entry.symbol,
                    message=(
                        f"📥 {entry.symbol}: الجزء الثاني جاهز. "
                        f"السعر {current:.4f} {entry.currency} وصل لمستوى "
                        f"الجزء 2 ({entry.part2_price:.4f} {entry.currency}). "
                        f"متوسط التكلفة بعد التنفيذ: {entry.average_cost:.4f} {entry.currency}."
                    ),
                ))

            # Part 3 trigger (only if Part 2 is filled)
            elif entry.part2_filled and not entry.part3_filled and current <= entry.part3_price:
                alerts.append(GuardAlert(
                    level="info",
                    kind="part3_trigger",
                    symbol=entry.symbol,
                    message=(
                        f"📥 {entry.symbol}: الجزء الثالث جاهز. "
                        f"السعر {current:.4f} {entry.currency} وصل لمستوى "
                        f"الجزء 3 ({entry.part3_price:.4f} {entry.currency}). "
                        f"متوسط التكلفة الكامل: {entry.average_cost:.4f} {entry.currency}."
                    ),
                ))

        # Most severe first
        level_order = {"critical": 0, "warning": 1, "info": 2}
        alerts.sort(key=lambda a: level_order.get(a.level, 9))
        return alerts

    def summary(self, prices: dict[str, float]) -> list[dict]:
        """Return a summary of all entries with current status."""
        rows = []
        for e in self._entries:
            current = prices.get(e.symbol)
            rows.append({
                "symbol": e.symbol,
                "part1_price": e.part1_price,
                "part2_price": e.part2_price,
                "part3_price": e.part3_price,
                "part1_filled": e.part1_filled,
                "part2_filled": e.part2_filled,
                "part3_filled": e.part3_filled,
                "current_price": current,
                "average_cost": e.average_cost,
                "currency": e.currency,
            })
        return rows
