"""Email Sender — Section 14: Gmail Connector Integration.

Sends daily HTML reports and critical alerts via the Gmail MCP connector
(tool: mcp__7b2dbf57__send_message).

This module does NOT call Gmail directly with SMTP or any external library.
It prepares the payload and delegates to the Gmail MCP connector,
which requires the user's approval for each send.

IS_PAPER=True  READ_ONLY=True
RC5 — Section 14  |  Read-only analysis. No orders, no broker actions.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)

IS_PAPER = True
READ_ONLY = True

# Default recipient (from project memory 2026-11-14)
DEFAULT_RECIPIENT = "amgadelsayed76@gmail.com"


@dataclass
class EmailMessage:
    """Prepared email message ready for the Gmail MCP connector."""
    to: str
    subject: str
    html_body: str
    plain_body: str = ""
    reply_to: str = ""


class EmailSender:
    """
    Prepares email messages for the Gmail MCP connector.

    Usage
    -----
    sender = EmailSender()
    msg = sender.prepare_daily_report(html_content, alert_count=3)
    # Then call the Gmail MCP connector with msg.to, msg.subject, msg.html_body
    """

    def __init__(self, recipient: str = DEFAULT_RECIPIENT) -> None:
        self.recipient = recipient

    def prepare_daily_report(
        self,
        html_content: str,
        alert_count: int = 0,
        date_str: Optional[str] = None,
    ) -> EmailMessage:
        """
        Prepare the daily portfolio report email.

        Parameters
        ----------
        html_content : str
            Full HTML from DailyReport.render_html().
        alert_count : int
            Number of active alerts (shown in subject line).
        date_str : str, optional
            Date string for subject. Defaults to today UTC.

        Returns
        -------
        EmailMessage
        """
        if date_str is None:
            date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        alert_note = f" | {alert_count} تنبيه" if alert_count else ""
        subject = f"📊 Quant Time Machine — تقرير {date_str}{alert_note}"

        plain = (
            f"تقرير Quant Time Machine اليومي — {date_str}\n"
            f"عدد التنبيهات: {alert_count}\n"
            f"[التقرير الكامل بالـHTML مرفق في نص البريد]"
        )

        return EmailMessage(
            to=self.recipient,
            subject=subject,
            html_body=html_content,
            plain_body=plain,
        )

    def prepare_critical_alert(
        self,
        symbol: Optional[str],
        message: str,
        level: str = "critical",
    ) -> EmailMessage:
        """
        Prepare a standalone critical alert email (fires immediately, not daily).

        Parameters
        ----------
        symbol : str, optional
            Affected symbol.
        message : str
            Alert message text.
        level : str
            "critical" | "warning" | "info".

        Returns
        -------
        EmailMessage
        """
        emoji = {"critical": "⛔", "warning": "⚠️", "info": "ℹ️"}.get(level, "🔔")
        sym_part = f" [{symbol}]" if symbol else ""
        subject = f"{emoji} QTM تنبيه{sym_part} — {level.upper()}"

        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        html_body = f"""<!DOCTYPE html>
<html dir="rtl" lang="ar">
<head><meta charset="utf-8"><title>{subject}</title></head>
<body style="font-family:Arial;background:#0f1117;color:#e2e8f0;padding:20px;direction:rtl">
  <h2 style="color:{'#dc2626' if level=='critical' else '#d97706' if level=='warning' else '#2563eb'}">{emoji} {subject}</h2>
  <p style="font-size:1.1em">{message}</p>
  <p style="color:#94a3b8;font-size:0.8em">وقت التنبيه: {ts} | IS_PAPER=True | READ_ONLY=True</p>
</body>
</html>"""

        return EmailMessage(
            to=self.recipient,
            subject=subject,
            html_body=html_body,
            plain_body=f"{emoji} QTM Alert: {message}\n\n{ts}",
        )

    @staticmethod
    def gmail_send_kwargs(msg: EmailMessage) -> dict:
        """
        Return kwargs dict for the Gmail MCP connector send_message tool.

        The caller passes these kwargs directly to the Gmail MCP tool:
            mcp__7b2dbf57__send_message(**sender.gmail_send_kwargs(msg))

        Returns
        -------
        dict with keys: to, subject, body
        """
        return {
            "to": msg.to,
            "subject": msg.subject,
            "body": msg.html_body or msg.plain_body,
        }


def send_report(
    html_content: str,
    alert_count: int = 0,
    recipient: str = DEFAULT_RECIPIENT,
    date_str: Optional[str] = None,
) -> dict:
    """
    Convenience function: prepare report email kwargs for Gmail MCP.

    Returns the kwargs dict ready for `mcp__7b2dbf57__send_message`.
    Does NOT actually send — the calling code must invoke the MCP connector.
    """
    sender = EmailSender(recipient=recipient)
    msg = sender.prepare_daily_report(html_content, alert_count, date_str)
    return EmailSender.gmail_send_kwargs(msg)
