"""Macro Regime Detector — QTM v1.3.0.

Classifies the current macroeconomic environment into one of 8 regimes
based on the combination of inflation trend and rate trend.

IS_PAPER=True | EXECUTION_BLOCKED=True | READ_ONLY=True

8 Macro Regimes:
  1. GOLDILOCKS         : Falling inflation + Falling/stable rates → best for growth stocks
  2. REFLATION          : Rising inflation + Falling rates → commodities, energy
  3. STAGFLATION        : Rising inflation + Rising rates → defensive, commodities
  4. OVERHEATING        : High inflation + Aggressive hikes → risk-off
  5. RECOVERY           : Low inflation + Falling rates → risk-on, small-cap
  6. TIGHTENING         : Rising inflation + Rising rates → value, energy
  7. RECESSION          : Falling inflation + Falling rates (easing) → bonds, defensive
  8. NEUTRAL_TRANSITION : No clear signal → balanced / wait

Regime scoring uses:
  - CPI YoY trend (3-month change)
  - Fed Funds Rate trend (3-month change)
  - Real rates level
  - Yield curve slope
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

IS_PAPER = True
EXECUTION_BLOCKED = True
READ_ONLY = True

REGIME_DESCRIPTIONS = {
    "GOLDILOCKS":        "🟢 Goldilocks — Falling inflation + stable/falling rates. Best for Nasdaq tech & growth.",
    "REFLATION":         "🟡 Reflation — Rising inflation + falling rates. Favors commodities & energy.",
    "STAGFLATION":       "🔴 Stagflation — Rising inflation + rising rates. Risk-off; commodities, cash.",
    "OVERHEATING":       "🟠 Overheating — High inflation + aggressive hikes. Defensive positioning.",
    "RECOVERY":          "🟢 Recovery — Low inflation + falling rates. Risk-on; growth, small-cap.",
    "TIGHTENING":        "🟠 Tightening — Inflation above target + rising rates. Value & energy over growth.",
    "RECESSION":         "🔵 Recession — Falling inflation + Fed easing. Bonds, defensive, quality.",
    "NEUTRAL_TRANSITION":"⚪ Neutral Transition — Mixed signals. Balanced allocation, wait for confirmation.",
}

REGIME_EQUITY_PREFERENCE = {
    "GOLDILOCKS":        ["XLK", "XLC", "NVDA", "MSFT", "GOOGL", "META"],
    "REFLATION":         ["XLE", "XLB", "XLI", "CL=F", "BZ=F"],
    "STAGFLATION":       ["XLE", "XLU", "XLV", "Gold"],
    "OVERHEATING":       ["Cash", "XLU", "XLV", "Short Duration"],
    "RECOVERY":          ["XLK", "XLY", "SPCX", "SMCI", "Small Cap"],
    "TIGHTENING":        ["XLE", "XLF", "XLV", "Value"],
    "RECESSION":         ["XLU", "XLV", "TLT", "Defensive", "Quality"],
    "NEUTRAL_TRANSITION":["Balanced", "Wait for confirmation"],
}


@dataclass
class MacroRegimeSnapshot:
    regime: str
    description: str
    score_inflation: float    # +1 rising, -1 falling, 0 stable
    score_rates: float        # +1 rising, -1 falling, 0 stable
    cpi_trend_3m: Optional[float] = None   # 3-month CPI change
    ffr_trend_3m: Optional[float] = None   # 3-month FFR change (bps)
    real_rate: Optional[float] = None
    yield_inverted: bool = False
    equity_preference: list[str] = field(default_factory=list)
    reasoning: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    fetched_at: str = field(
        default_factory=lambda: datetime.now(tz=timezone.utc).isoformat()
    )

    def to_dict(self) -> dict:
        return self.__dict__


class MacroRegimeDetector:
    """Classify the current macro regime from FRED data."""

    def __init__(self, fred_client=None) -> None:
        self._fred = fred_client

    def classify(self) -> MacroRegimeSnapshot:
        """Return current macro regime."""
        warnings: list[str] = []
        reasoning: list[str] = []

        cpi_trend = ffr_trend = real_rate = None
        yield_inverted = False

        # ── CPI trend (3-month change) ────────────────────────────────────────
        try:
            if self._fred:
                cpi = self._fred.get_series("CPIAUCSL", "2022-01-01").dropna()
                if len(cpi) >= 4:
                    yoy = cpi.pct_change(12) * 100
                    yoy = yoy.dropna()
                    if len(yoy) >= 4:
                        cpi_trend = float(yoy.iloc[-1]) - float(yoy.iloc[-4])
                        reasoning.append(
                            f"CPI YoY trend 3m: {cpi_trend:+.2f}pp "
                            f"({'rising' if cpi_trend > 0.1 else 'falling' if cpi_trend < -0.1 else 'stable'})"
                        )
        except Exception as exc:
            warnings.append(f"CPI trend error: {exc}")

        # ── FFR trend (3-month change, in bps) ────────────────────────────────
        try:
            if self._fred:
                ffr = self._fred.get_series("DFEDTARU", "2022-01-01").dropna()
                if len(ffr) >= 90:
                    ffr_trend = (float(ffr.iloc[-1]) - float(ffr.iloc[-90])) * 100
                    reasoning.append(
                        f"FFR trend 3m: {ffr_trend:+.0f}bps "
                        f"({'hiking' if ffr_trend > 0 else 'cutting' if ffr_trend < 0 else 'on hold'})"
                    )
        except Exception as exc:
            warnings.append(f"FFR trend error: {exc}")

        # ── Real rate ─────────────────────────────────────────────────────────
        try:
            if self._fred:
                y10 = self._fred.get_series("GS10", "2022-01-01").dropna()
                cpi_yoy_s = None
                if self._fred:
                    cpi2 = self._fred.get_series("CPIAUCSL", "2022-01-01").dropna()
                    if len(cpi2) >= 13:
                        cpi_yoy_s = float(cpi2.pct_change(12).dropna().iloc[-1] * 100)
                if not y10.empty and cpi_yoy_s is not None:
                    real_rate = float(y10.iloc[-1]) - cpi_yoy_s
                    reasoning.append(f"Real rate: {real_rate:+.2f}%")
        except Exception as exc:
            warnings.append(f"Real rate error: {exc}")

        # ── Yield curve ───────────────────────────────────────────────────────
        try:
            if self._fred:
                spread = self._fred.get_series("T10Y2Y", "2022-01-01").dropna()
                if not spread.empty:
                    yield_inverted = float(spread.iloc[-1]) < 0
                    reasoning.append(f"Yield curve: {'inverted' if yield_inverted else 'normal'} ({float(spread.iloc[-1]):+.2f}%)")
        except Exception as exc:
            warnings.append(f"Yield curve error: {exc}")

        # ── Classify regime ───────────────────────────────────────────────────
        score_inf = _trend_score(cpi_trend, threshold=0.15)
        score_rate = _trend_score(ffr_trend, threshold=5) if ffr_trend is not None else 0.0

        regime = _pick_regime(score_inf, score_rate, real_rate, yield_inverted)

        return MacroRegimeSnapshot(
            regime=regime,
            description=REGIME_DESCRIPTIONS.get(regime, regime),
            score_inflation=score_inf,
            score_rates=score_rate,
            cpi_trend_3m=cpi_trend,
            ffr_trend_3m=ffr_trend,
            real_rate=real_rate,
            yield_inverted=yield_inverted,
            equity_preference=REGIME_EQUITY_PREFERENCE.get(regime, []),
            reasoning=reasoning,
            warnings=warnings,
        )


def _trend_score(value: Optional[float], threshold: float = 0.1) -> float:
    if value is None:
        return 0.0
    if value > threshold:
        return 1.0
    if value < -threshold:
        return -1.0
    return 0.0


def _pick_regime(
    score_inf: float,
    score_rate: float,
    real_rate: Optional[float],
    yield_inverted: bool,
) -> str:
    # Recession signal: inverted curve + Fed cutting
    if yield_inverted and score_rate < 0:
        return "RECESSION"

    # Stagflation: rising inflation + rising rates (worst for equities)
    if score_inf > 0 and score_rate > 0:
        if real_rate is not None and real_rate > 2:
            return "OVERHEATING"
        return "STAGFLATION"

    # Tightening: inflation above target + rising rates
    if score_inf > 0 and score_rate >= 0:
        return "TIGHTENING"

    # Reflation: rising inflation + falling/stable rates
    if score_inf > 0 and score_rate <= 0:
        return "REFLATION"

    # Goldilocks: falling inflation + stable/rising rates (not aggressive)
    if score_inf < 0 and score_rate <= 0:
        return "GOLDILOCKS"

    # Recovery: low inflation + falling rates
    if score_inf <= 0 and score_rate < 0:
        return "RECOVERY"

    return "NEUTRAL_TRANSITION"
