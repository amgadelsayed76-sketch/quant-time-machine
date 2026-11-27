"""Tests for Section 14: Unified Reporting & Alerting System.

Covers: PriceMonitor, PortfolioGuard, AlertEngine, DailyReport, EmailSender.

IS_PAPER=True  READ_ONLY=True
RC5 — Section 14
"""
import pytest
from datetime import datetime, timezone

# ─── PriceMonitor ────────────────────────────────────────────────────────────

from quant.alerts.price_monitor import PriceLevel, PriceMonitor


def test_price_monitor_stop_breach():
    m = PriceMonitor()
    m.add(PriceLevel("INTC", "stop", 18.50, label="INTC وقف"))
    alerts = m.check({"INTC": 17.80})
    assert len(alerts) == 1
    assert alerts[0].level_type == "stop"
    assert alerts[0].direction == "at_or_below"
    assert alerts[0].current_price == 17.80


def test_price_monitor_target_hit():
    m = PriceMonitor()
    m.add(PriceLevel("NVDA", "target", 189.00, label="NVDA هدف"))
    alerts = m.check({"NVDA": 191.00})
    assert len(alerts) == 1
    assert alerts[0].level_type == "target"
    assert alerts[0].direction == "at_or_above"


def test_price_monitor_no_alert_between_levels():
    m = PriceMonitor()
    m.add(PriceLevel("INTC", "stop", 18.50))
    m.add(PriceLevel("INTC", "target", 25.00))
    alerts = m.check({"INTC": 20.00})
    assert alerts == []


def test_price_monitor_near_stop():
    m = PriceMonitor(near_pct=0.02)
    m.add(PriceLevel("SMCI", "stop", 30.00, label="SMCI وقف"))
    # 1% above stop — within 2% → near alert
    alerts = m.check({"SMCI": 30.30})
    assert any("near" in a.level_type for a in alerts)


def test_price_monitor_missing_symbol_skipped():
    m = PriceMonitor()
    m.add(PriceLevel("CBRS", "stop", 100.00))
    alerts = m.check({"INTC": 20.00})  # CBRS not in prices
    assert alerts == []


def test_price_monitor_support_alert():
    m = PriceMonitor()
    m.add(PriceLevel("USAR", "support", 15.00, currency="USD"))
    alerts = m.check({"USAR": 14.80})
    assert alerts[0].level_type == "support"


def test_price_monitor_pct_from_level():
    m = PriceMonitor()
    m.add(PriceLevel("INTC", "stop", 20.00))
    alerts = m.check({"INTC": 18.00})
    assert abs(alerts[0].pct_from_level - (-0.10)) < 1e-6


# ─── PortfolioGuard ───────────────────────────────────────────────────────────

from quant.alerts.portfolio_guard import (
    GuardAlert, PortfolioGuard, ThreePartEntry,
)


def test_three_part_entry_prices():
    entry = ThreePartEntry("INTC", part1_price=20.00)
    assert abs(entry.part2_price - 16.00) < 0.01    # -20%
    assert abs(entry.part3_price - 12.80) < 0.01    # -20% from 16


def test_portfolio_guard_drawdown_halt():
    guard = PortfolioGuard()
    alerts = guard.check({}, drawdown=0.21)
    assert any(a.kind == "drawdown_halt" for a in alerts)
    assert any(a.level == "critical" for a in alerts)


def test_portfolio_guard_drawdown_half_size():
    guard = PortfolioGuard()
    alerts = guard.check({}, drawdown=0.12)
    assert any(a.kind == "drawdown_half_size" for a in alerts)
    assert any(a.level == "warning" for a in alerts)


def test_portfolio_guard_no_drawdown():
    guard = PortfolioGuard()
    alerts = guard.check({}, drawdown=0.05)
    assert all(a.kind not in ("drawdown_halt", "drawdown_half_size") for a in alerts)


def test_portfolio_guard_part2_trigger():
    guard = PortfolioGuard()
    entry = ThreePartEntry("INTC", part1_price=20.00)  # part2 at 16.00
    guard.add_entry(entry)
    alerts = guard.check({"INTC": 15.90})
    assert any(a.kind == "part2_trigger" and a.symbol == "INTC" for a in alerts)


def test_portfolio_guard_part3_not_before_part2():
    guard = PortfolioGuard()
    entry = ThreePartEntry("INTC", part1_price=20.00, part2_filled=False)
    # part3 price is 12.80; even if price is below that, should not fire part3
    guard.add_entry(entry)
    alerts = guard.check({"INTC": 12.00})
    # part2 fires, part3 does NOT (part2 not yet filled)
    kinds = [a.kind for a in alerts]
    assert "part2_trigger" in kinds
    assert "part3_trigger" not in kinds


def test_portfolio_guard_part3_trigger_when_part2_filled():
    guard = PortfolioGuard()
    entry = ThreePartEntry("INTC", part1_price=20.00, part2_filled=True)
    guard.add_entry(entry)
    # part3 price = 12.80
    alerts = guard.check({"INTC": 12.50})
    assert any(a.kind == "part3_trigger" and a.symbol == "INTC" for a in alerts)


def test_portfolio_guard_severity_order():
    guard = PortfolioGuard()
    entry = ThreePartEntry("NVDA", part1_price=120.00)
    guard.add_entry(entry)
    alerts = guard.check({"NVDA": 94.00}, drawdown=0.22)
    # critical (drawdown_halt) must come before info (part2_trigger)
    levels = [a.level for a in alerts]
    assert levels.index("critical") < levels.index("info")


def test_portfolio_guard_summary():
    guard = PortfolioGuard()
    guard.add_entry(ThreePartEntry("SPCX", part1_price=140.00))
    rows = guard.summary({"SPCX": 135.00})
    assert rows[0]["symbol"] == "SPCX"
    assert abs(rows[0]["part2_price"] - 112.00) < 0.01


# ─── AlertEngine ─────────────────────────────────────────────────────────────

from quant.alerts.alert_engine import AlertEngine, AlertEvent


def test_alert_engine_combines_sources():
    engine = AlertEngine()
    engine.price_monitor.add(PriceLevel("INTC", "stop", 18.00))
    engine.portfolio_guard.add_entry(ThreePartEntry("INTC", part1_price=20.00))
    # price 15.80: below stop (18.00) → price_monitor fires;
    # below part2 level (16.00) → portfolio_guard fires
    events = engine.run({"INTC": 15.80}, drawdown=0.05)
    sources = {e.source for e in events}
    assert "price_monitor" in sources
    assert "portfolio_guard" in sources


def test_alert_engine_empty_prices():
    engine = AlertEngine()
    engine.price_monitor.add(PriceLevel("INTC", "stop", 18.00))
    events = engine.run({}, drawdown=0.0)
    assert events == []


def test_alert_engine_critical_first():
    engine = AlertEngine()
    engine.price_monitor.add(PriceLevel("INTC", "target", 25.00))
    engine.portfolio_guard.add_entry(ThreePartEntry("INTC", part1_price=20.00))
    events = engine.run({"INTC": 26.00}, drawdown=0.25)
    levels = [e.level for e in events]
    assert levels[0] == "critical"


def test_alert_engine_run_summary_keys():
    engine = AlertEngine()
    summary = engine.run_summary({"INTC": 20.00})
    assert "total" in summary
    assert "critical" in summary
    assert "warning" in summary
    assert "info" in summary
    assert "events" in summary


# ─── DailyReport ─────────────────────────────────────────────────────────────

from quant.reporting.daily_report import (
    DailyReport, PositionRow, build_report, _pct, _num,
)


def test_pct_helper_positive():
    assert _pct(0.1234) == "+12.34%"


def test_pct_helper_negative():
    assert _pct(-0.05) == "-5.00%"


def test_num_helper_currency():
    assert _num(140.0, currency="USD") == "140.00 USD"


def test_position_row_pnl():
    row = PositionRow("SPCX", 140.00, 155.00, 189.00, "USD")
    assert abs(row.pnl_pct - (15 / 140)) < 1e-6


def test_position_row_to_target():
    row = PositionRow("SPCX", 140.00, 155.00, 189.00, "USD")
    expected = (189.00 - 155.00) / 155.00
    assert abs(row.to_target_pct - expected) < 1e-6


def test_daily_report_renders_html():
    summary = {"total": 1, "critical": [], "warning": [], "info": [],
                "events": [], "drawdown": 0.05,
                "generated_at": datetime.now(timezone.utc).isoformat()}
    report = DailyReport(
        positions=[PositionRow("INTC", 20.00, 21.50, 27.00, "USD")],
        alert_summary=summary,
        three_part_summary=[],
    )
    html = report.render_html()
    assert "<!DOCTYPE html>" in html
    assert "INTC" in html
    assert "IS_PAPER" in html
    assert "RC5" in html


def test_build_report_uses_entry_prices():
    prices = {"SPCX": 155.00, "USAR": 14.00, "INTC": 21.00}
    summary = {"total": 0, "critical": [], "warning": [], "info": [],
                "events": [], "drawdown": 0.0,
                "generated_at": datetime.now(timezone.utc).isoformat()}
    report = build_report(prices, summary)
    syms = [p.symbol for p in report.positions]
    assert "SPCX" in syms
    assert "USAR" in syms


def test_build_report_skips_missing_prices():
    prices = {"SPCX": 155.00}  # only SPCX
    summary = {"total": 0, "critical": [], "warning": [], "info": [],
                "events": [], "drawdown": 0.0,
                "generated_at": datetime.now(timezone.utc).isoformat()}
    report = build_report(prices, summary)
    assert all(p.symbol == "SPCX" for p in report.positions)


# ─── EmailSender ─────────────────────────────────────────────────────────────

from quant.reporting.email_sender import EmailSender, send_report


def test_email_sender_daily_report_subject():
    sender = EmailSender()
    msg = sender.prepare_daily_report("<html></html>", alert_count=3, date_str="2026-11-27")
    assert "2026-11-27" in msg.subject
    assert "3 تنبيه" in msg.subject


def test_email_sender_no_alerts_subject():
    sender = EmailSender()
    msg = sender.prepare_daily_report("<html></html>", alert_count=0, date_str="2026-11-27")
    assert "تنبيه" not in msg.subject


def test_email_sender_critical_alert():
    sender = EmailSender()
    msg = sender.prepare_critical_alert("INTC", "INTC وصل لمستوى الوقف", level="critical")
    assert "INTC" in msg.subject
    assert "CRITICAL" in msg.subject
    assert "⛔" in msg.subject


def test_email_sender_gmail_kwargs():
    sender = EmailSender()
    msg = sender.prepare_daily_report("<html>test</html>", alert_count=1)
    kwargs = EmailSender.gmail_send_kwargs(msg)
    assert "to" in kwargs
    assert "subject" in kwargs
    assert "body" in kwargs
    assert kwargs["to"] == "amgadelsayed76@gmail.com"


def test_send_report_convenience():
    kwargs = send_report("<html>test</html>", alert_count=2, date_str="2026-11-27")
    assert "to" in kwargs
    assert "2026-11-27" in kwargs["subject"]
