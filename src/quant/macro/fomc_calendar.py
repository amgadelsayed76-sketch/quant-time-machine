"""FOMC Calendar & Fed Policy History.

Fetches FOMC meeting dates and rate decisions from FRED.
Provides the structured meeting calendar with outcomes.

IS_PAPER=True | EXECUTION_BLOCKED=True | READ_ONLY=True

Data sources:
  FRED DFEDTARU / DFEDTARL — Fed Funds Rate target bands (daily, official)
  federalreserve.gov/monetarypolicy/fomccalendars.htm — meeting dates (HTML)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

IS_PAPER = True
EXECUTION_BLOCKED = True
READ_ONLY = True

# FOMC meeting schedule 2024–2026 (from federalreserve.gov, updated manually)
# Format: (year, month, day_start, day_end)
_FOMC_SCHEDULE: list[tuple[int, int, int, int]] = [
    # 2024
    (2024, 1, 30, 31), (2024, 3, 19, 20), (2024, 4, 30, 1),
    (2024, 6, 11, 12), (2024, 7, 30, 31), (2024, 9, 17, 18),
    (2024, 11, 6, 7),  (2024, 12, 17, 18),
    # 2025
    (2025, 1, 28, 29), (2025, 3, 18, 19), (2025, 5, 6, 7),
    (2025, 6, 17, 18), (2025, 7, 29, 30), (2025, 9, 16, 17),
    (2025, 10, 28, 29),(2025, 12, 9, 10),
    # 2026
    (2026, 1, 27, 28), (2026, 3, 17, 18), (2026, 4, 28, 29),
    (2026, 6, 16, 17), (2026, 7, 28, 29), (2026, 9, 15, 16),
    (2026, 10, 27, 28),(2026, 12, 15, 16),
]


@dataclass
class FOMCMeeting:
    """A single FOMC meeting with outcome if known."""
    start_date: date
    end_date: date
    decision_date: date     # = end_date (statement released ~2:00 PM ET)
    rate_before: Optional[float] = None   # FFR upper target before meeting
    rate_after:  Optional[float] = None   # FFR upper target after meeting
    change_bps:  Optional[int]   = None   # rate change in basis points
    tone:        str = "UNKNOWN"          # HAWKISH / NEUTRAL / DOVISH
    is_past:     bool = False

    def __post_init__(self) -> None:
        self.is_past = self.decision_date < date.today()
        if self.rate_before is not None and self.rate_after is not None:
            self.change_bps = round((self.rate_after - self.rate_before) * 100)


@dataclass
class FOMCCalendarSnapshot:
    meetings: list[FOMCMeeting] = field(default_factory=list)
    next_meeting: Optional[FOMCMeeting] = None
    last_meeting: Optional[FOMCMeeting] = None
    current_rate: Optional[float] = None
    fetched_at: str = field(
        default_factory=lambda: datetime.now(tz=timezone.utc).isoformat()
    )

    def days_to_next(self) -> Optional[int]:
        if self.next_meeting is None:
            return None
        return (self.next_meeting.decision_date - date.today()).days

    def to_dict(self) -> dict:
        return {
            "current_rate": self.current_rate,
            "next_meeting": self.next_meeting.decision_date.isoformat() if self.next_meeting else None,
            "days_to_next": self.days_to_next(),
            "last_meeting": self.last_meeting.decision_date.isoformat() if self.last_meeting else None,
            "last_change_bps": self.last_meeting.change_bps if self.last_meeting else None,
            "fetched_at": self.fetched_at,
        }


class FOMCCalendar:
    """FOMC meeting calendar with rate history from FRED."""

    def __init__(self, fred_client=None) -> None:
        self._fred = fred_client
        self._rate_history: Optional[pd.Series] = None

    def _load_rate_history(self) -> pd.Series:
        if self._rate_history is not None:
            return self._rate_history
        if self._fred is None:
            logger.warning("FOMCCalendar: no FRED client — rate history unavailable")
            return pd.Series(dtype=float)
        s = self._fred.get_series("DFEDTARU", "2015-01-01")
        self._rate_history = s
        return s

    def _rate_at(self, dt: date) -> Optional[float]:
        history = self._load_rate_history()
        if history.empty:
            return None
        ts = pd.Timestamp(dt)
        idx = history.index[history.index <= ts]
        if idx.empty:
            return None
        return float(history[idx[-1]])

    def get_meetings(
        self,
        start: Optional[date] = None,
        end: Optional[date] = None,
    ) -> list[FOMCMeeting]:
        """Return FOMC meetings, optionally filtered by date range."""
        meetings = []
        for year, month, day_start, day_end in _FOMC_SCHEDULE:
            # Handle month boundary (e.g. April 30 → May 1)
            d_start = date(year, month, day_start)
            if day_end < day_start:
                # crosses month boundary
                next_month = month + 1 if month < 12 else 1
                next_year = year if month < 12 else year + 1
                d_end = date(next_year, next_month, day_end)
            else:
                d_end = date(year, month, day_end)

            if start and d_end < start:
                continue
            if end and d_start > end:
                continue

            rate_before = self._rate_at(d_start - timedelta(days=1))
            rate_after  = self._rate_at(d_end)
            meetings.append(FOMCMeeting(
                start_date=d_start,
                end_date=d_end,
                decision_date=d_end,
                rate_before=rate_before,
                rate_after=rate_after,
            ))
        return meetings

    def get_snapshot(self) -> FOMCCalendarSnapshot:
        """Return current FOMC calendar snapshot."""
        today = date.today()
        all_meetings = self.get_meetings()
        past = [m for m in all_meetings if m.is_past]
        future = [m for m in all_meetings if not m.is_past]
        return FOMCCalendarSnapshot(
            meetings=all_meetings,
            next_meeting=future[0] if future else None,
            last_meeting=past[-1] if past else None,
            current_rate=self._rate_at(today),
        )

    def get_rate_history(self, start: Optional[str] = None) -> pd.Series:
        """Return Fed Funds Rate upper target as a pandas Series."""
        if self._fred is None:
            return pd.Series(name="FFR_UPPER", dtype=float)
        return self._fred.get_series("DFEDTARU", start)

    def get_hike_cut_dates(self, start: Optional[str] = None) -> list[dict]:
        """Return list of dates when the Fed changed rates, with bps change."""
        history = self.get_rate_history(start)
        if history.empty:
            return []
        changes = history.diff().dropna()
        changes = changes[changes != 0]
        return [
            {"date": str(ts.date()), "change_bps": round(val * 100)}
            for ts, val in changes.items()
        ]
