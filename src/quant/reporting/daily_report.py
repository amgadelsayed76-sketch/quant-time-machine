"""Daily Report — Section 14: Unified HTML Report Generator.

Generates a full Arabic HTML report containing:
  - Portfolio P&L snapshot (US + UAE positions)
  - Alert summary (critical / warning / info)
  - Three-part entry status table

IS_PAPER=True  READ_ONLY=True
RC5 — Section 14  |  No orders placed, no broker actions taken.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

IS_PAPER = True
READ_ONLY = True

# Portfolio entry prices (memory 2026-11-15)
_ENTRY_PRICES: dict[str, tuple[float, str]] = {
    # (entry_price, currency)
    "SPCX":       (140.00, "USD"),
    "USAR":       (16.00,  "USD"),
    "SMCI":       (31.50,  "USD"),
    "CBRS":       (114.00, "USD"),
    "INTC":       (20.00,  "USD"),   # approximate; use positions.json when available
    "MRVL":       (60.00,  "USD"),
    "NVDA":       (100.00, "USD"),
    "QBTS":       (4.00,   "USD"),
    "ALPHADHABI": (7.50,   "AED"),
    "EMPOWER":    (1.58,   "AED"),
    "FERTIGLB":   (2.50,   "AED"),
}

# Targets (+35% from entry per Claude-sets-targets rule)
_TARGETS: dict[str, float] = {
    sym: round(ep * 1.35, 2) for sym, (ep, _) in _ENTRY_PRICES.items()
}
# Override known targets
_TARGETS["SPCX"]    = 189.00  # confirmed: $140 → $189
_TARGETS["EMPOWER"] = 2.00    # confirmed target


def _pct(value: float, decimals: int = 2) -> str:
    """Format as percentage string with sign."""
    sign = "+" if value >= 0 else ""
    return f"{sign}{value * 100:.{decimals}f}%"


def _num(value: float, decimals: int = 2, currency: str = "") -> str:
    """Format as number string with optional currency."""
    suffix = f" {currency}" if currency else ""
    return f"{value:,.{decimals}f}{suffix}"


def _level_badge(level: str) -> str:
    colors = {"critical": "#dc2626", "warning": "#d97706", "info": "#2563eb"}
    labels = {"critical": "⛔ حرج", "warning": "⚠️ تحذير", "info": "ℹ️ معلومة"}
    color = colors.get(level, "#6b7280")
    label = labels.get(level, level)
    return (
        f'<span style="background:{color};color:#fff;padding:2px 8px;'
        f'border-radius:4px;font-size:0.8em">{label}</span>'
    )


@dataclass
class PositionRow:
    """Single row in the portfolio table."""
    symbol: str
    entry_price: float
    current_price: float
    target_price: float
    currency: str = "USD"
    pnl_pct: float = field(init=False)
    to_target_pct: float = field(init=False)

    def __post_init__(self) -> None:
        if self.entry_price:
            self.pnl_pct = (self.current_price - self.entry_price) / self.entry_price
        else:
            self.pnl_pct = 0.0
        if self.current_price and self.target_price:
            self.to_target_pct = (self.target_price - self.current_price) / self.current_price
        else:
            self.to_target_pct = 0.0


@dataclass
class DailyReport:
    """
    Builds and renders an Arabic HTML daily report.

    Parameters
    ----------
    positions : list[PositionRow]
        Portfolio positions with current prices.
    alert_summary : dict
        Output of AlertEngine.run_summary().
    three_part_summary : list[dict]
        Output of PortfolioGuard.summary().
    generated_at : datetime, optional
        Report timestamp (UTC).
    """
    positions: list[PositionRow]
    alert_summary: dict
    three_part_summary: list[dict]
    generated_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    def render_html(self) -> str:
        """Render the full HTML report as a string."""
        ts = self.generated_at.strftime("%Y-%m-%d %H:%M UTC")
        positions_html = self._positions_table()
        alerts_html = self._alerts_section()
        three_part_html = self._three_part_table()

        return f"""<!DOCTYPE html>
<html dir="rtl" lang="ar">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>تقرير Quant Time Machine اليومي</title>
<style>
  body {{ font-family: Arial, Helvetica, sans-serif; background:#0f1117; color:#e2e8f0;
         margin:0; padding:20px; direction:rtl; }}
  h1 {{ color:#60a5fa; margin-bottom:4px; }}
  h2 {{ color:#93c5fd; border-bottom:1px solid #334155; padding-bottom:6px; }}
  .meta {{ color:#94a3b8; font-size:0.85em; margin-bottom:24px; }}
  table {{ border-collapse:collapse; width:100%; margin-bottom:24px; }}
  th {{ background:#1e293b; color:#94a3b8; text-align:center; padding:8px 12px; font-size:0.85em; }}
  td {{ padding:8px 12px; text-align:center; border-bottom:1px solid #1e293b; }}
  tr:hover td {{ background:#1e293b55; }}
  .pos  {{ color:#34d399; }}
  .neg  {{ color:#f87171; }}
  .neu  {{ color:#94a3b8; }}
  .alert-row {{ padding:10px 14px; margin-bottom:8px; border-radius:6px;
               border-right:4px solid; }}
  .alert-critical {{ background:#450a0a; border-color:#dc2626; }}
  .alert-warning  {{ background:#451a03; border-color:#d97706; }}
  .alert-info     {{ background:#082f49; border-color:#2563eb; }}
  .badge-paper {{ background:#065f46; color:#6ee7b7; padding:3px 10px;
                  border-radius:12px; font-size:0.8em; display:inline-block; margin-bottom:16px; }}
</style>
</head>
<body>
<h1>📊 تقرير Quant Time Machine اليومي</h1>
<p class="meta">تاريخ التقرير: {ts}</p>
<span class="badge-paper">IS_PAPER=True | READ_ONLY=True | RC5 Section 14</span>

{positions_html}
{alerts_html}
{three_part_html}

<p style="color:#475569;font-size:0.75em;margin-top:32px">
  هذا التقرير للمعلومات فقط. لا توصيات، لا أوامر تداول.
</p>
</body>
</html>"""

    def _positions_table(self) -> str:
        if not self.positions:
            return "<p>لا توجد مراكز مسجلة.</p>"

        rows = ""
        for p in self.positions:
            pnl_cls = "pos" if p.pnl_pct >= 0 else "neg"
            tgt_cls = "pos" if p.to_target_pct >= 0 else "neg"
            rows += (
                f"<tr>"
                f"<td><strong>{p.symbol}</strong></td>"
                f"<td>{_num(p.entry_price, currency=p.currency)}</td>"
                f"<td>{_num(p.current_price, currency=p.currency)}</td>"
                f"<td>{_num(p.target_price, currency=p.currency)}</td>"
                f'<td class="{pnl_cls}">{_pct(p.pnl_pct)}</td>'
                f'<td class="{tgt_cls}">{_pct(p.to_target_pct)}</td>'
                f"</tr>\n"
            )

        return f"""
<h2>📁 المحفظة</h2>
<table>
  <thead>
    <tr>
      <th>الرمز</th><th>سعر الشراء</th><th>السعر الحالي</th>
      <th>الهدف</th><th>ربح/خسارة</th><th>للهدف</th>
    </tr>
  </thead>
  <tbody>
{rows}
  </tbody>
</table>"""

    def _alerts_section(self) -> str:
        total = self.alert_summary.get("total", 0)
        events = self.alert_summary.get("events", [])
        if total == 0:
            return "<h2>🔔 التنبيهات</h2><p>لا تنبيهات نشطة.</p>"

        rows = ""
        for ev in events:
            cls = f"alert-{ev.level}"
            badge = _level_badge(ev.level)
            sym = f"[{ev.symbol}] " if ev.symbol else ""
            rows += (
                f'<div class="alert-row {cls}">'
                f"{badge} {sym}{ev.message}"
                f"</div>\n"
            )

        return f"""
<h2>🔔 التنبيهات ({total})</h2>
{rows}"""

    def _three_part_table(self) -> str:
        if not self.three_part_summary:
            return ""

        rows = ""
        for entry in self.three_part_summary:
            sym = entry["symbol"]
            cur = entry.get("current_price")
            cur_str = _num(cur, currency=entry["currency"]) if cur else "—"
            p1 = "✅" if entry["part1_filled"] else "⬜"
            p2 = "✅" if entry["part2_filled"] else "⬜"
            p3 = "✅" if entry["part3_filled"] else "⬜"
            rows += (
                f"<tr>"
                f"<td><strong>{sym}</strong></td>"
                f"<td>{_num(entry['part1_price'], currency=entry['currency'])}</td>"
                f"<td>{_num(entry['part2_price'], currency=entry['currency'])}</td>"
                f"<td>{_num(entry['part3_price'], currency=entry['currency'])}</td>"
                f"<td>{cur_str}</td>"
                f"<td>{p1} {p2} {p3}</td>"
                f"</tr>\n"
            )

        return f"""
<h2>📥 الدخول بثلاثة أجزاء</h2>
<table>
  <thead>
    <tr>
      <th>الرمز</th><th>الجزء 1</th><th>الجزء 2 (−20%)</th>
      <th>الجزء 3 (−20%)</th><th>السعر الحالي</th><th>الحالة</th>
    </tr>
  </thead>
  <tbody>
{rows}
  </tbody>
</table>"""


def build_report(
    prices: dict[str, float],
    alert_summary: dict,
    three_part_summary: Optional[list[dict]] = None,
    positions_override: Optional[list[dict]] = None,
) -> DailyReport:
    """
    Convenience constructor: build a DailyReport from live prices.

    Parameters
    ----------
    prices : dict
        {symbol: current_price}
    alert_summary : dict
        From AlertEngine.run_summary().
    three_part_summary : list[dict], optional
        From PortfolioGuard.summary().
    positions_override : list[dict], optional
        Custom position list (each dict: symbol, entry_price, current_price,
        target_price, currency). If None, uses _ENTRY_PRICES + _TARGETS.

    Returns
    -------
    DailyReport
    """
    if positions_override is not None:
        positions = [PositionRow(**p) for p in positions_override]
    else:
        positions = []
        for sym, (entry_price, currency) in _ENTRY_PRICES.items():
            current = prices.get(sym)
            if current is None:
                continue
            target = _TARGETS.get(sym, round(entry_price * 1.35, 2))
            positions.append(PositionRow(
                symbol=sym,
                entry_price=entry_price,
                current_price=current,
                target_price=target,
                currency=currency,
            ))

    return DailyReport(
        positions=positions,
        alert_summary=alert_summary,
        three_part_summary=three_part_summary or [],
    )
