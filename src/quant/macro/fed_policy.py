"""Fed Policy Intelligence Engine — QTM v1.3.0.

Classifies the Federal Reserve's policy stance from rate history,
yield curve, inflation context, and balance sheet data.

IS_PAPER=True | EXECUTION_BLOCKED=True | READ_ONLY=True

Tone classification:
  HAWKISH           : aggressive rate hikes, restrictive stance
  MODERATELY_HAWKISH: gradual tightening
  NEUTRAL           : on hold, data-dependent
  MODERATELY_DOVISH : gradual easing
  DOVISH            : aggressive cuts or QE

Scoring rubric (each signal adds to a continuous score -2..+2):
  +2 = strongly hawkish, -2 = strongly dovish

  Rate trend (+/-0.5 per recent hike/cut, max ±1.5)
  Yield curve spread (+/- 0.5): steepening = hawkish outlook
  Inflation vs target (CPI-2%): >2pp above = +0.5, <-1pp = -0.5
  Real rate (10Y - CPI): positive real rate = hawkish, negative = dovish
  Balance sheet trend: shrinking (QT) = +0.3, expanding (QE) = -0.3
  Fed Funds Rate level vs neutral (~2.5%): above = +0.3, below = -0.3
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

IS_PAPER = True
EXECUTION_BLOCKED = True
READ_ONLY = True

FED_NEUTRAL_RATE = 2.5    # Long-run neutral Fed Funds Rate estimate
FED_INFLATION_TARGET = 2.0

TONE_LABELS = {
    "HAWKISH":            "🔴 Hawkish",
    "MODERATELY_HAWKISH": "🟠 Moderately Hawkish",
    "NEUTRAL":            "🟡 Neutral",
    "MODERATELY_DOVISH":  "🟢 Moderately Dovish",
    "DOVISH":             "🔵 Dovish",
}

TONE_EMOJI = {
    "HAWKISH":            "🔴",
    "MODERATELY_HAWKISH": "🟠",
    "NEUTRAL":            "🟡",
    "MODERATELY_DOVISH":  "🟢",
    "DOVISH":             "🔵",
}


@dataclass
class FedPolicySignal:
    name: str
    value: float          # actual metric value
    contribution: float   # score contribution (-2..+2)
    description: str      # human-readable explanation


@dataclass
class FedPolicySnapshot:
    tone: str                           # HAWKISH / NEUTRAL / DOVISH etc.
    score: float                        # -2 (dovish) to +2 (hawkish)
    emoji: str
    ffr_upper: Optional[float] = None
    ffr_lower: Optional[float] = None
    ffr_change_90d: Optional[float] = None   # bps change over last 90 days
    cpi_yoy:   Optional[float] = None
    real_rate: Optional[float] = None        # 10Y yield - CPI YoY
    yield_spread_10y2y: Optional[float] = None
    balance_sheet_trend: str = "UNKNOWN"     # EXPANDING / CONTRACTING / FLAT
    signals: list[FedPolicySignal] = field(default_factory=list)
    reasoning: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    as_of: Optional[str] = None
    fetched_at: str = field(
        default_factory=lambda: datetime.now(tz=timezone.utc).isoformat()
    )

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "signals"}
        d["signals"] = [s.__dict__ for s in self.signals]
        return d


class FedPolicyEngine:
    """Classify Fed policy stance from rate history and macro data.

    Requires a FREDClient for data. Falls back gracefully with NEUTRAL
    classification when data is unavailable.
    """

    def __init__(self, fred_client=None) -> None:
        self._fred = fred_client

    def classify(self) -> FedPolicySnapshot:
        """Return current Fed policy snapshot."""
        warnings: list[str] = []
        signals: list[FedPolicySignal] = []
        reasoning: list[str] = []
        total_score = 0.0

        # ── 1. Fed Funds Rate level and recent trend ──────────────────────────
        ffr_upper = ffr_lower = ffr_change_90d = None
        try:
            if self._fred:
                ffr_s = self._fred.get_series("DFEDTARU", "2020-01-01")
                if not ffr_s.empty:
                    ffr_upper = float(ffr_s.iloc[-1])
                    contrib, ffr_change_90d = _rate_level_signal(ffr_s)
                    total_score += contrib
                    signals.append(FedPolicySignal(
                        name="FFR Level",
                        value=ffr_upper,
                        contribution=contrib,
                        description=f"Fed Funds Rate {ffr_upper:.2f}% (neutral={FED_NEUTRAL_RATE}%)",
                    ))
                    reasoning.append(f"FFR {ffr_upper:.2f}% vs neutral {FED_NEUTRAL_RATE}%")

                ffr_lo = self._fred.get_series("DFEDTARL", "2020-01-01")
                if not ffr_lo.empty:
                    ffr_lower = float(ffr_lo.iloc[-1])

        except Exception as exc:
            warnings.append(f"FFR data error: {exc}")

        # ── 2. Rate trend (hikes vs cuts in last 12 months) ───────────────────
        try:
            if self._fred and ffr_upper is not None:
                ffr_s = self._fred.get_series("DFEDTARU", "2023-01-01")
                trend_contrib, trend_bps = _rate_trend_signal(ffr_s)
                total_score += trend_contrib
                signals.append(FedPolicySignal(
                    name="Rate Trend",
                    value=trend_bps,
                    contribution=trend_contrib,
                    description=f"Net rate change last 12m: {trend_bps:+.0f}bps",
                ))
                reasoning.append(f"Rate trend: {trend_bps:+.0f}bps last 12 months")
        except Exception as exc:
            warnings.append(f"Rate trend error: {exc}")

        # ── 3. CPI vs target ──────────────────────────────────────────────────
        cpi_yoy = real_rate = None
        try:
            if self._fred:
                cpi = self._fred.get_series("CPIAUCSL", "2020-01-01")
                if not cpi.empty:
                    cpi_mom = cpi.pct_change(12) * 100
                    cpi_yoy = float(cpi_mom.dropna().iloc[-1])
                    contrib = _inflation_signal(cpi_yoy)
                    total_score += contrib
                    signals.append(FedPolicySignal(
                        name="CPI vs Target",
                        value=cpi_yoy,
                        contribution=contrib,
                        description=f"CPI YoY {cpi_yoy:.1f}% (target={FED_INFLATION_TARGET}%)",
                    ))
                    reasoning.append(f"CPI {cpi_yoy:.1f}% vs target {FED_INFLATION_TARGET}%")
        except Exception as exc:
            warnings.append(f"CPI data error: {exc}")

        # ── 4. Real rate (10Y - CPI) ──────────────────────────────────────────
        try:
            if self._fred and cpi_yoy is not None:
                y10 = self._fred.get_series("GS10", "2022-01-01")
                if not y10.empty:
                    y10_last = float(y10.dropna().iloc[-1])
                    real_rate = round(y10_last - cpi_yoy, 2)
                    contrib = 0.3 if real_rate > 0 else -0.3
                    total_score += contrib
                    signals.append(FedPolicySignal(
                        name="Real Rate",
                        value=real_rate,
                        contribution=contrib,
                        description=f"Real 10Y rate: {real_rate:+.2f}%",
                    ))
                    reasoning.append(f"Real rate {real_rate:+.2f}% ({'positive=restrictive' if real_rate > 0 else 'negative=accommodative'})")
        except Exception as exc:
            warnings.append(f"Real rate error: {exc}")

        # ── 5. Yield curve spread ─────────────────────────────────────────────
        yield_spread = None
        try:
            if self._fred:
                spread_s = self._fred.get_series("T10Y2Y", "2022-01-01")
                if not spread_s.empty:
                    yield_spread = float(spread_s.dropna().iloc[-1])
                    contrib = 0.2 if yield_spread > 0.5 else (-0.2 if yield_spread < 0 else 0.0)
                    total_score += contrib
                    signals.append(FedPolicySignal(
                        name="Yield Curve",
                        value=yield_spread,
                        contribution=contrib,
                        description=f"10Y-2Y spread: {yield_spread:+.2f}%",
                    ))
                    reasoning.append(f"Yield curve {yield_spread:+.2f}% ({'normal' if yield_spread > 0 else 'inverted'})")
        except Exception as exc:
            warnings.append(f"Yield curve error: {exc}")

        # ── 6. Balance sheet trend ────────────────────────────────────────────
        balance_trend = "UNKNOWN"
        try:
            if self._fred:
                bs = self._fred.get_series("WALCL", "2022-01-01")
                if not bs.empty and len(bs) >= 13:
                    recent = float(bs.dropna().iloc[-1])
                    year_ago = float(bs.dropna().iloc[-53]) if len(bs) >= 53 else float(bs.dropna().iloc[0])
                    pct = (recent - year_ago) / year_ago * 100
                    if pct > 2:
                        balance_trend = "EXPANDING"
                        total_score -= 0.3
                    elif pct < -2:
                        balance_trend = "CONTRACTING"
                        total_score += 0.3
                    else:
                        balance_trend = "FLAT"
                    signals.append(FedPolicySignal(
                        name="Balance Sheet",
                        value=pct,
                        contribution=0.3 if pct < -2 else (-0.3 if pct > 2 else 0),
                        description=f"Fed BS {pct:+.1f}% YoY ({balance_trend})",
                    ))
                    reasoning.append(f"Fed balance sheet {balance_trend} ({pct:+.1f}% YoY)")
        except Exception as exc:
            warnings.append(f"Balance sheet error: {exc}")

        # ── Classify ──────────────────────────────────────────────────────────
        tone = _score_to_tone(total_score)
        as_of = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")

        return FedPolicySnapshot(
            tone=tone,
            score=round(total_score, 3),
            emoji=TONE_EMOJI.get(tone, "⚪"),
            ffr_upper=ffr_upper,
            ffr_lower=ffr_lower,
            ffr_change_90d=ffr_change_90d,
            cpi_yoy=cpi_yoy,
            real_rate=real_rate,
            yield_spread_10y2y=yield_spread,
            balance_sheet_trend=balance_trend,
            signals=signals,
            reasoning=reasoning,
            warnings=warnings,
            as_of=as_of,
        )


def _rate_level_signal(ffr_series: "pd.Series") -> tuple[float, Optional[float]]:
    """Score based on FFR level vs neutral rate."""
    if ffr_series.empty:
        return 0.0, None
    current = float(ffr_series.dropna().iloc[-1])
    diff = current - FED_NEUTRAL_RATE
    contrib = max(-0.5, min(0.5, diff * 0.25))
    # 90-day change
    s = ffr_series.dropna()
    if len(s) >= 90:
        change_90d = (float(s.iloc[-1]) - float(s.iloc[-90])) * 100
    else:
        change_90d = None
    return contrib, change_90d


def _rate_trend_signal(ffr_series: "pd.Series") -> tuple[float, float]:
    """Score based on net rate change over last 12 months."""
    s = ffr_series.dropna()
    if len(s) < 2:
        return 0.0, 0.0
    end   = float(s.iloc[-1])
    start = float(s.iloc[-min(252, len(s))])
    bps   = (end - start) * 100
    contrib = max(-1.0, min(1.0, bps * 0.015))
    return contrib, bps


def _inflation_signal(cpi_yoy: float) -> float:
    """Score based on CPI vs Fed target."""
    gap = cpi_yoy - FED_INFLATION_TARGET
    if gap > 2:
        return 0.5
    if gap > 1:
        return 0.25
    if gap < -1:
        return -0.5
    return 0.0


def _score_to_tone(score: float) -> str:
    if score >= 1.2:
        return "HAWKISH"
    if score >= 0.4:
        return "MODERATELY_HAWKISH"
    if score > -0.4:
        return "NEUTRAL"
    if score > -1.2:
        return "MODERATELY_DOVISH"
    return "DOVISH"
