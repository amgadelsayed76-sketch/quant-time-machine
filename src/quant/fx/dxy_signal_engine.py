"""DXY Signal Engine — USD Regime Classifier — QTM v1.2.0.

Classifies the current USD regime into one of five states:
  STRONG_BULLISH | MODERATE_BULLISH | NEUTRAL | MODERATE_BEARISH | STRONG_BEARISH

Also scores each stock's expected exposure to the current DXY regime.

IS_PAPER=True | EXECUTION_BLOCKED=True | READ_ONLY=True
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from .dxy_provider import DXYProvider, _compute_snapshot, DataQualityError
from .currency_strength import CurrencyStrengthProvider, CSIResult

logger = logging.getLogger(__name__)

IS_PAPER = True
EXECUTION_BLOCKED = True
READ_ONLY = True

# ── Regime thresholds ───────────────────────────────────────────────────────────
# Score scale: each rule adds/subtracts from a running total.
# Final score is mapped to regime.
_REGIME_THRESHOLDS = {
    "STRONG_BULLISH":    1.5,
    "MODERATE_BULLISH":  0.5,
    "NEUTRAL":          -0.5,
    "MODERATE_BEARISH": -1.5,
    # below -1.5 → STRONG_BEARISH
}


class DXYSignalEngine:
    """
    Analyses the current DXY data snapshot and CSI to produce a USD regime signal.

    Scoring rules (each rule adds to a running total):
    ──────────────────────────────────────────────────
    Price above SMA-20   → +0.3
    Price above SMA-50   → +0.3
    Price above SMA-200  → +0.4   (most important)
    1-week change > +0.5% → +0.3
    1-month change > +1%  → +0.4
    RSI-14 > 55          → +0.2
    RSI-14 < 45          → -0.2
    ATR% < 0.3           → +0.1  (low vol = trend continuation)
    CSI USD rank 1-2     → +0.4
    CSI USD rank 7-8     → -0.4
    (inverted signs for all bearish conditions)

    Usage
    -----
    engine = DXYSignalEngine()
    regime = engine.classify()
    # regime.regime  → 'STRONG_BULLISH' | ...
    # regime.score   → -2.0 .. +2.0
    """

    def __init__(
        self,
        dxy_provider: Optional[DXYProvider] = None,
        csi_provider: Optional[CurrencyStrengthProvider] = None,
    ) -> None:
        self._dxy = dxy_provider or DXYProvider()
        self._csi = csi_provider or CurrencyStrengthProvider()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def classify(self) -> "USDRegime":
        """
        Classify the current USD regime.

        Returns
        -------
        USDRegime
        """
        # 1. DXY snapshot
        try:
            snap = self._dxy.get_snapshot()
        except Exception as exc:
            logger.warning("DXYSignalEngine: snapshot failed: %s", exc)
            snap = {}

        # 2. CSI
        csi: Optional[CSIResult] = None
        try:
            csi = self._csi.get_strength()
        except Exception as exc:
            logger.warning("DXYSignalEngine: CSI failed: %s", exc)

        # 3. Score
        score, reasoning, warnings = self._score(snap, csi)

        # 4. Map score → regime
        regime = self._score_to_regime(score)

        return USDRegime(
            regime=regime,
            score=round(score, 3),
            dxy_price=snap.get("price"),
            dxy_change_1d=snap.get("change_1d_pct"),
            dxy_change_1w=snap.get("change_1w_pct"),
            dxy_change_1m=snap.get("change_1m_pct"),
            rsi_14=snap.get("rsi_14"),
            above_sma20=snap.get("above_sma20"),
            above_sma50=snap.get("above_sma50"),
            above_sma200=snap.get("above_sma200"),
            atr_pct=snap.get("atr_pct"),
            csi_usd_score=csi.scores.get("USD") if csi else None,
            csi_usd_rank=csi.usd_rank if csi else None,
            source=snap.get("source", "unknown"),
            as_of=snap.get("as_of"),
            reasoning=reasoning,
            warnings=warnings,
        )

    def score_stock_exposure(
        self,
        ticker: str,
        exposure_score: float,       # from DXYImpactAnalyzer (-1 .. +1)
        regime: Optional["USDRegime"] = None,
    ) -> "StockDXYScore":
        """
        Score a stock's expected benefit/risk from the current DXY regime.

        Parameters
        ----------
        ticker : str
        exposure_score : float
            From DXYExposureResult.exposure_score (-1 = fully USD-negative,
            +1 = fully USD-positive).
        regime : USDRegime, optional
            If None, calls classify().

        Returns
        -------
        StockDXYScore
        """
        if regime is None:
            regime = self.classify()

        # Align regime direction (bullish = positive score) with stock exposure
        # regime.score ∈ [-2, +2]; exposure_score ∈ [-1, +1]
        # Combined signal: how much the regime amplifies or dampens the stock
        combined = regime.score * exposure_score  # range [-2, +2]

        if combined > 0.5:
            label = "Favourable"       # regime and exposure aligned positively
        elif combined < -0.5:
            label = "Unfavourable"     # regime headwind for this stock
        else:
            label = "Neutral"

        expected_impact_pct = round(combined * 0.5, 2)  # rough heuristic: ±1% per unit

        return StockDXYScore(
            ticker=ticker,
            regime=regime.regime,
            regime_score=regime.score,
            exposure_score=exposure_score,
            combined_score=round(combined, 3),
            label=label,
            expected_impact_pct=expected_impact_pct,
        )

    # ------------------------------------------------------------------
    # Scoring logic
    # ------------------------------------------------------------------

    @staticmethod
    def _score(
        snap: dict,
        csi: Optional[CSIResult],
    ) -> tuple[float, list[str], list[str]]:
        """Return (total_score, reasoning_lines, warnings)."""
        score = 0.0
        reasoning: list[str] = []
        warnings: list[str] = []

        if not snap:
            warnings.append("No DXY snapshot available — regime set to NEUTRAL")
            return 0.0, reasoning, warnings

        # -- SMA relationship --
        above_20 = snap.get("above_sma20")
        above_50 = snap.get("above_sma50")
        above_200 = snap.get("above_sma200")

        if above_200 is True:
            score += 0.4
            reasoning.append("DXY above SMA-200 (+0.4)")
        elif above_200 is False:
            score -= 0.4
            reasoning.append("DXY below SMA-200 (−0.4)")

        if above_50 is True:
            score += 0.3
            reasoning.append("DXY above SMA-50 (+0.3)")
        elif above_50 is False:
            score -= 0.3
            reasoning.append("DXY below SMA-50 (−0.3)")

        if above_20 is True:
            score += 0.3
            reasoning.append("DXY above SMA-20 (+0.3)")
        elif above_20 is False:
            score -= 0.3
            reasoning.append("DXY below SMA-20 (−0.3)")

        # -- Momentum --
        chg_1w = snap.get("change_1w_pct")
        chg_1m = snap.get("change_1m_pct")

        if chg_1w is not None:
            if chg_1w > 0.5:
                score += 0.3
                reasoning.append(f"1-week change +{chg_1w:.2f}% (+0.3)")
            elif chg_1w < -0.5:
                score -= 0.3
                reasoning.append(f"1-week change {chg_1w:.2f}% (−0.3)")

        if chg_1m is not None:
            if chg_1m > 1.0:
                score += 0.4
                reasoning.append(f"1-month change +{chg_1m:.2f}% (+0.4)")
            elif chg_1m < -1.0:
                score -= 0.4
                reasoning.append(f"1-month change {chg_1m:.2f}% (−0.4)")

        # -- RSI --
        rsi = snap.get("rsi_14")
        if rsi is not None:
            if rsi > 55:
                score += 0.2
                reasoning.append(f"RSI-14 = {rsi:.1f} (bullish momentum, +0.2)")
            elif rsi < 45:
                score -= 0.2
                reasoning.append(f"RSI-14 = {rsi:.1f} (bearish momentum, −0.2)")

        # -- Volatility --
        atr_pct = snap.get("atr_pct")
        if atr_pct is not None and atr_pct < 0.3:
            score += 0.1
            reasoning.append(f"ATR% = {atr_pct:.2f}% (low vol, trend favourable, +0.1)")

        # -- CSI rank --
        if csi is not None:
            usd_rank = csi.usd_rank
            usd_score = csi.scores.get("USD", 50.0)
            if usd_rank in (1, 2):
                score += 0.4
                reasoning.append(f"USD CSI rank #{usd_rank} (score={usd_score:.1f}/100, +0.4)")
            elif usd_rank in (7, 8):
                score -= 0.4
                reasoning.append(f"USD CSI rank #{usd_rank} (score={usd_score:.1f}/100, −0.4)")
            elif usd_rank in (3, 4):
                score += 0.1
                reasoning.append(f"USD CSI rank #{usd_rank} (+0.1)")
            elif usd_rank in (5, 6):
                score -= 0.1
                reasoning.append(f"USD CSI rank #{usd_rank} (−0.1)")
        else:
            warnings.append("CSI not available — no currency strength adjustment applied")

        # Clamp to [-2, +2]
        score = max(-2.0, min(2.0, score))

        if snap.get("stale"):
            warnings.append(f"DXY data is stale (last update: {snap.get('as_of', 'unknown')})")

        return score, reasoning, warnings

    @staticmethod
    def _score_to_regime(score: float) -> str:
        if score >= 1.5:
            return "STRONG_BULLISH"
        if score >= 0.5:
            return "MODERATE_BULLISH"
        if score >= -0.5:
            return "NEUTRAL"
        if score >= -1.5:
            return "MODERATE_BEARISH"
        return "STRONG_BEARISH"


# ═══════════════════════════════════════════════════════════════════════════════
# Result types
# ═══════════════════════════════════════════════════════════════════════════════

class USDRegime:
    """Holds the classified USD regime and supporting data."""

    def __init__(
        self,
        regime: str,
        score: float,
        dxy_price: Optional[float],
        dxy_change_1d: Optional[float],
        dxy_change_1w: Optional[float],
        dxy_change_1m: Optional[float],
        rsi_14: Optional[float],
        above_sma20: Optional[bool],
        above_sma50: Optional[bool],
        above_sma200: Optional[bool],
        atr_pct: Optional[float],
        csi_usd_score: Optional[float],
        csi_usd_rank: Optional[int],
        source: str,
        as_of: Optional[str],
        reasoning: list[str],
        warnings: list[str],
    ) -> None:
        self.regime = regime
        self.score = score
        self.dxy_price = dxy_price
        self.dxy_change_1d = dxy_change_1d
        self.dxy_change_1w = dxy_change_1w
        self.dxy_change_1m = dxy_change_1m
        self.rsi_14 = rsi_14
        self.above_sma20 = above_sma20
        self.above_sma50 = above_sma50
        self.above_sma200 = above_sma200
        self.atr_pct = atr_pct
        self.csi_usd_score = csi_usd_score
        self.csi_usd_rank = csi_usd_rank
        self.source = source
        self.as_of = as_of
        self.reasoning = reasoning
        self.warnings = warnings
        self.computed_at = datetime.now(tz=timezone.utc).isoformat()

    @property
    def emoji(self) -> str:
        return {
            "STRONG_BULLISH":    "🟢🟢",
            "MODERATE_BULLISH":  "🟢",
            "NEUTRAL":           "🟡",
            "MODERATE_BEARISH":  "🔴",
            "STRONG_BEARISH":    "🔴🔴",
        }.get(self.regime, "⚪")

    def to_dict(self) -> dict:
        return {
            "regime": self.regime,
            "score": self.score,
            "dxy_price": self.dxy_price,
            "dxy_change_1d": self.dxy_change_1d,
            "dxy_change_1w": self.dxy_change_1w,
            "dxy_change_1m": self.dxy_change_1m,
            "rsi_14": self.rsi_14,
            "above_sma20": self.above_sma20,
            "above_sma50": self.above_sma50,
            "above_sma200": self.above_sma200,
            "atr_pct": self.atr_pct,
            "csi_usd_score": self.csi_usd_score,
            "csi_usd_rank": self.csi_usd_rank,
            "source": self.source,
            "as_of": self.as_of,
            "reasoning": self.reasoning,
            "warnings": self.warnings,
            "computed_at": self.computed_at,
        }

    def __repr__(self) -> str:
        return (
            f"USDRegime({self.emoji} {self.regime}, "
            f"score={self.score:+.2f}, "
            f"DXY={self.dxy_price}, "
            f"as_of={self.as_of})"
        )


class StockDXYScore:
    """Holds a stock's DXY-adjusted exposure score for the current regime."""

    def __init__(
        self,
        ticker: str,
        regime: str,
        regime_score: float,
        exposure_score: float,
        combined_score: float,
        label: str,
        expected_impact_pct: float,
    ) -> None:
        self.ticker = ticker
        self.regime = regime
        self.regime_score = regime_score
        self.exposure_score = exposure_score
        self.combined_score = combined_score
        self.label = label
        self.expected_impact_pct = expected_impact_pct

    def to_dict(self) -> dict:
        return {
            "ticker": self.ticker,
            "regime": self.regime,
            "regime_score": self.regime_score,
            "exposure_score": self.exposure_score,
            "combined_score": self.combined_score,
            "label": self.label,
            "expected_impact_pct": self.expected_impact_pct,
        }

    def __repr__(self) -> str:
        return (
            f"StockDXYScore({self.ticker}: {self.label}, "
            f"combined={self.combined_score:+.3f}, "
            f"expected_impact={self.expected_impact_pct:+.2f}%)"
        )
