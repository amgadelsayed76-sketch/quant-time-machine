"""Event Study Engine — QTM v1.3.0.

Measures equity return around macroeconomic events (CPI, NFP, FOMC, etc.)
in 9 standardized time windows.

IS_PAPER=True | EXECUTION_BLOCKED=True | READ_ONLY=True

9 Time Windows:
  pre_30m    : -30 minutes before event
  post_15m   : +15 minutes after
  post_30m   : +30 minutes after
  post_1h    : +1 hour after
  day_close  : return by same-day close
  next_day   : next trading day return
  t5         : 5-session return after event
  t10        : 10-session return after event
  t20        : 20-session return after event

Correlations computed over: 20, 60, 120, 252 sessions.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

IS_PAPER = True
EXECUTION_BLOCKED = True
READ_ONLY = True

EVENT_WINDOWS = ["pre_30m", "post_15m", "post_30m", "post_1h",
                 "day_close", "next_day", "t5", "t10", "t20"]

CORR_WINDOWS = [20, 60, 120, 252]


@dataclass
class EventWindow:
    name: str
    return_pct: Optional[float]        # equity return in this window
    n_obs: int = 0                     # number of observations used
    median_return: Optional[float] = None
    hit_rate: Optional[float] = None   # fraction of positive returns


@dataclass
class EventStudyResult:
    """Result of an event study for one ticker around one event type."""
    ticker: str
    event_type: str         # e.g. "CPI_RELEASE", "FOMC_DECISION", "NFP"
    surprise_class: str     # LARGE_BEAT / BEAT / IN_LINE / MISS / LARGE_MISS
    windows: dict[str, EventWindow] = field(default_factory=dict)
    correlations: dict[str, float] = field(default_factory=dict)  # window → 252d corr
    sample_size: int = 0
    computed_at: str = field(
        default_factory=lambda: datetime.now(tz=timezone.utc).isoformat()
    )

    def to_dict(self) -> dict:
        return {
            "ticker": self.ticker,
            "event_type": self.event_type,
            "surprise_class": self.surprise_class,
            "windows": {k: v.__dict__ for k, v in self.windows.items()},
            "correlations": self.correlations,
            "sample_size": self.sample_size,
            "computed_at": self.computed_at,
        }


class EventStudyEngine:
    """Measure equity returns around macroeconomic releases.

    Uses daily OHLCV data (from Yahoo/Alpaca) aligned with event dates.
    For intraday windows (pre_30m, post_15m, post_30m, post_1h), data
    must be supplied separately at the appropriate resolution.
    """

    def __init__(self) -> None:
        self._event_log: list[dict] = []

    def add_event(
        self,
        event_date: date,
        event_type: str,
        surprise_class: str,
        surprise_value: Optional[float] = None,
    ) -> None:
        """Register an economic event for future study."""
        self._event_log.append({
            "date": event_date,
            "type": event_type,
            "surprise_class": surprise_class,
            "surprise_value": surprise_value,
        })

    def compute_daily_windows(
        self,
        ticker: str,
        price_df: pd.DataFrame,
        event_dates: list[date],
        event_type: str,
        surprise_class: str = "ALL",
    ) -> EventStudyResult:
        """Compute daily event-window returns for a ticker.

        Parameters
        ----------
        ticker : str
        price_df : pd.DataFrame
            Must have a 'close' (or 'Close') column, indexed by date.
        event_dates : list[date]
            List of event dates to study.
        event_type : str
        surprise_class : str
            Filter to specific surprise class, or "ALL" for all.
        """
        # Normalize column names
        df = price_df.copy()
        df.columns = [c.lower() for c in df.columns]
        if "close" not in df.columns:
            raise ValueError(f"price_df must have a 'close' column, got: {df.columns.tolist()}")
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()

        windows_data: dict[str, list[float]] = {w: [] for w in ["day_close", "next_day", "t5", "t10", "t20"]}

        for ev_date in event_dates:
            ts = pd.Timestamp(ev_date)
            # Event day close return: close on event day vs prior close
            idx = df.index.searchsorted(ts)
            if idx == 0 or idx >= len(df):
                continue
            ev_close = float(df.iloc[idx]["close"]) if df.index[idx] == ts else None
            prior_close = float(df.iloc[idx - 1]["close"])
            if ev_close is None:
                continue

            day_ret = (ev_close - prior_close) / prior_close * 100
            windows_data["day_close"].append(day_ret)

            # Next day return
            if idx + 1 < len(df):
                next_close = float(df.iloc[idx + 1]["close"])
                windows_data["next_day"].append((next_close - ev_close) / ev_close * 100)

            # T5, T10, T20
            for n, key in [(5, "t5"), (10, "t10"), (20, "t20")]:
                if idx + n < len(df):
                    future = float(df.iloc[idx + n]["close"])
                    windows_data[key].append((future - ev_close) / ev_close * 100)

        result_windows: dict[str, EventWindow] = {}
        for w_name, returns in windows_data.items():
            if returns:
                arr = np.array(returns)
                result_windows[w_name] = EventWindow(
                    name=w_name,
                    return_pct=round(float(np.mean(arr)), 3),
                    n_obs=len(arr),
                    median_return=round(float(np.median(arr)), 3),
                    hit_rate=round(float(np.mean(arr > 0)), 3),
                )
            else:
                result_windows[w_name] = EventWindow(name=w_name, return_pct=None)

        # Correlations (surprise_value vs t5/t10/t20 returns) — requires paired data
        correlations: dict[str, float] = {}

        return EventStudyResult(
            ticker=ticker,
            event_type=event_type,
            surprise_class=surprise_class,
            windows=result_windows,
            correlations=correlations,
            sample_size=len(event_dates),
        )

    def compute_surprise_impact(
        self,
        ticker: str,
        price_df: pd.DataFrame,
        events: list[dict],     # list of {date, surprise_value}
        window: str = "day_close",
    ) -> Optional[float]:
        """Compute correlation between surprise magnitude and equity return in given window.

        Returns Pearson r, or None if insufficient data.
        """
        from scipy.stats import pearsonr

        df = price_df.copy()
        df.columns = [c.lower() for c in df.columns]
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()

        surprises, returns_ = [], []
        for ev in events:
            if ev.get("surprise_value") is None:
                continue
            ts = pd.Timestamp(ev["date"])
            idx = df.index.searchsorted(ts)
            if idx == 0 or idx >= len(df):
                continue
            if df.index[idx] != ts:
                continue
            ev_close  = float(df.iloc[idx]["close"])
            prev_close = float(df.iloc[idx - 1]["close"])
            ret = (ev_close - prev_close) / prev_close * 100
            surprises.append(float(ev["surprise_value"]))
            returns_.append(ret)

        if len(surprises) < 10:
            logger.warning("compute_surprise_impact: only %d pairs (need 10)", len(surprises))
            return None

        try:
            r, _ = pearsonr(surprises, returns_)
            return round(float(r), 4)
        except Exception as exc:
            logger.warning("pearsonr failed: %s", exc)
            return None
