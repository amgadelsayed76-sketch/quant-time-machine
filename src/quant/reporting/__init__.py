"""Quant Time Machine — Section 14: Unified Reporting.

IS_PAPER=True  READ_ONLY=True
RC5 — Section 14
"""
from quant.reporting.daily_report import DailyReport, build_report
from quant.reporting.email_sender import EmailSender, send_report

__all__ = ["DailyReport", "build_report", "EmailSender", "send_report"]
