"""FX Intelligence Integration — QTM v1.2.0.

Bridges src/quant/fx/ with the existing QTM engines:
  - MonteCarloEngine  : optional DXY return-distribution adjustment
  - Regime detection  : USD regime as a third dimension via describe_regimes_with_dxy()
  - RiskEngine        : FX headwind/tailwind warnings via augment_risk_decision()

Usage
-----
# Adjust returns before passing to MonteCarloEngine:
from quant.fx.integration import dxy_adjust_returns
adj_returns = dxy_adjust_returns(raw_returns, exposure_score=-0.4, regime_score=1.2)

# Add FX context to a RiskEngine TradeDecision:
from quant.fx.integration import augment_risk_decision
augmented = augment_risk_decision(decision, ticker="NVDA", exposure_score=-0.4,
                                  regime_score=1.2, regime_label="MODERATE_BULLISH")

# Full snapshot (dashboard / reporting):
from quant.fx.integration import fx_intelligence_snapshot
snap = fx_intelligence_snapshot()

IS_PAPER=True | EXECUTION_BLOCKED=True | READ_ONLY=True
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

# Conservative scaling: 1 basis point per unit of combined DXY impact per bar.
# combined = regime_score (-2..+2) * exposure_score (-1..+1) → range [-2, +2]
_DEFAULT_DRIFT_SCALE = 0.0001   # 1 bp/bar per unit of combined impact


# ═══════════════════════════════════════════════════════════════════════════════
# Return-distribution adjustment
# ═══════════════════════════════════════════════════════════════════════════════

def dxy_adjust_returns(
    returns: pd.Series,
    exposure_score: float,
    regime_score: float,
    scale: float = _DEFAULT_DRIFT_SCALE,
) -> pd.Series:
    """Shift a return series to account for the current DXY regime.

    Parameters
    ----------
    returns : pd.Series
        Daily (or bar) simple returns for the equity.
    exposure_score : float
        From DXYImpactAnalyzer (-1 = fully USD-negative, +1 = fully USD-positive).
    regime_score : float
        From DXYSignalEngine.classify().score (-2.0 .. +2.0).
    scale : float
        Drift per bar per unit of combined impact. Default 0.0001 (1 bp/bar).

    Returns
    -------
    pd.Series
        Adjusted returns. The original series is not mutated.

    Notes
    -----
    The adjustment is a constant per-bar drift added to every return in the pool.
    For a USD-negative stock (exposure_score < 0) in a STRONG_BULLISH USD regime
    (regime_score ≈ +1.5), the combined impact is negative → the pool is shifted
    down, reducing simulated target-first probabilities slightly.

    This is intentionally conservative (small scale) and transparent: the
    drift_disclosure already captured in MonteCarloEngine will show the adjustment.
    """
    combined = regime_score * exposure_score          # range [-2, +2]
    drift_per_bar = combined * scale                   # e.g. -0.0001 per bar
    return returns + drift_per_bar


# ═══════════════════════════════════════════════════════════════════════════════
# Risk decision augmentation
# ═══════════════════════════════════════════════════════════════════════════════

def augment_risk_decision(
    decision: object,
    *,
    ticker: str,
    exposure_score: float,
    regime_score: float,
    regime_label: str,
    exposure_label: str = "",
) -> object:
    """Add DXY headwind/tailwind context to a RiskEngine TradeDecision in-place.

    Parameters
    ----------
    decision : TradeDecision
        The decision object from RiskEngine.evaluate_trade(). Modified in-place.
    ticker : str
    exposure_score : float   From DXYImpactAnalyzer (-1 .. +1).
    regime_score : float     From DXYSignalEngine (-2 .. +2).
    regime_label : str       e.g. "MODERATE_BULLISH"
    exposure_label : str     e.g. "Negative" or "Weak Negative"

    Returns
    -------
    The same decision object (modified in-place for convenience).
    """
    combined = regime_score * exposure_score
    if combined < -0.5:
        severity = "HEADWIND" if combined > -1.5 else "STRONG HEADWIND"
        msg = (
            f"FX {severity}: {ticker} has {exposure_label or 'negative'} DXY exposure "
            f"(score={exposure_score:+.2f}) and USD regime is {regime_label} "
            f"(score={regime_score:+.2f}). "
            f"Combined DXY impact = {combined:+.2f}. "
            "Consider reducing position size or waiting for a regime shift."
        )
        if hasattr(decision, "warnings"):
            decision.warnings.append(msg)
    elif combined > 0.5:
        severity = "TAILWIND" if combined < 1.5 else "STRONG TAILWIND"
        msg = (
            f"FX {severity}: {ticker} has {exposure_label or 'positive'} DXY exposure "
            f"and USD regime is {regime_label}. Combined impact = {combined:+.2f}."
        )
        if hasattr(decision, "warnings"):
            decision.warnings.append(msg)

    return decision


# ═══════════════════════════════════════════════════════════════════════════════
# Regime enrichment
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class RegimeDescriptionWithDXY:
    """Wraps an existing RegimeDescription and adds the USD dimension."""
    directional_label: str
    dynamics_label: str
    hurst_exponent: float
    variance_ratio: float
    per_regime_stats: dict = field(default_factory=dict)
    transition_matrix: dict = field(default_factory=dict)
    avg_duration_bars: float = 0.0
    labelled_fraction: float = 0.0
    # USD dimension
    usd_regime: str = "NEUTRAL"
    usd_regime_score: float = 0.0
    usd_regime_reasoning: list[str] = field(default_factory=list)
    usd_as_of: Optional[str] = None
    computed_at: str = field(
        default_factory=lambda: datetime.now(tz=timezone.utc).isoformat()
    )


def describe_regimes_with_dxy(
    close: pd.Series,
    *,
    dxy_engine=None,
) -> RegimeDescriptionWithDXY:
    """Classify price/dynamics regimes and add USD dimension from DXYSignalEngine.

    Parameters
    ----------
    close : pd.Series  Closing prices (must have enough bars for regime detection).
    dxy_engine : DXYSignalEngine, optional  Injected for testing; created lazily otherwise.

    Returns
    -------
    RegimeDescriptionWithDXY
    """
    from quant.simulation.regime import describe_regimes  # import here to avoid circular dep

    base = describe_regimes(close)

    usd_regime_label = "NEUTRAL"
    usd_score = 0.0
    usd_reasoning: list[str] = []
    usd_as_of: Optional[str] = None

    try:
        if dxy_engine is None:
            from quant.fx.dxy_signal_engine import DXYSignalEngine
            dxy_engine = DXYSignalEngine()
        regime = dxy_engine.classify()
        usd_regime_label = regime.regime
        usd_score = regime.score
        usd_reasoning = regime.reasoning
        usd_as_of = regime.as_of
    except Exception as exc:
        logger.warning("describe_regimes_with_dxy: DXY classify failed: %s", exc)
        usd_reasoning = [f"DXY classify failed: {exc}"]

    return RegimeDescriptionWithDXY(
        directional_label=base.directional_label,
        dynamics_label=base.dynamics_label,
        hurst_exponent=base.hurst_exponent,
        variance_ratio=base.variance_ratio,
        per_regime_stats={k: v.__dict__ for k, v in base.per_regime_stats.items()},
        transition_matrix={k: dict(v) for k, v in base.transition_matrix.items()},
        avg_duration_bars=base.avg_duration_bars,
        labelled_fraction=base.labelled_fraction,
        usd_regime=usd_regime_label,
        usd_regime_score=usd_score,
        usd_regime_reasoning=usd_reasoning,
        usd_as_of=usd_as_of,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Full snapshot  (used by dashboard and reports)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class FXIntelligenceSnapshot:
    """Combined FX intelligence for the dashboard and reports."""
    usd_regime: str
    usd_score: float
    usd_emoji: str
    dxy_price: Optional[float]
    dxy_change_1d: Optional[float]
    dxy_change_1w: Optional[float]
    dxy_change_1m: Optional[float]
    rsi_14: Optional[float]
    above_sma20: Optional[bool]
    above_sma50: Optional[bool]
    above_sma200: Optional[bool]
    reasoning: list[str]
    warnings: list[str]
    csi_scores: dict[str, float]
    csi_ranked: list[str]
    usd_rank: int
    source: str
    as_of: Optional[str]
    computed_at: str

    def to_dict(self) -> dict:
        return self.__dict__


def fx_intelligence_snapshot(
    *,
    dxy_engine=None,
    csi_provider=None,
) -> FXIntelligenceSnapshot:
    """Build a combined FX Intelligence snapshot for the dashboard.

    Both providers are created lazily and can be injected for testing.
    Returns a snapshot even if one provider fails (uses defaults).
    """
    usd_regime = "NEUTRAL"
    usd_score = 0.0
    usd_emoji = "🟡"
    dxy_price = dxy_1d = dxy_1w = dxy_1m = rsi_14 = None
    above_20 = above_50 = above_200 = None
    reasoning: list[str] = []
    warnings: list[str] = []
    source = "unknown"
    as_of = None

    try:
        if dxy_engine is None:
            from quant.fx.dxy_signal_engine import DXYSignalEngine
            dxy_engine = DXYSignalEngine()
        regime = dxy_engine.classify()
        usd_regime = regime.regime
        usd_score = regime.score
        usd_emoji = regime.emoji
        dxy_price = regime.dxy_price
        dxy_1d = regime.dxy_change_1d
        dxy_1w = regime.dxy_change_1w
        dxy_1m = regime.dxy_change_1m
        rsi_14 = regime.rsi_14
        above_20 = regime.above_sma20
        above_50 = regime.above_sma50
        above_200 = regime.above_sma200
        reasoning = regime.reasoning
        warnings = regime.warnings
        source = regime.source
        as_of = regime.as_of
    except Exception as exc:
        logger.warning("fx_intelligence_snapshot: DXY engine failed: %s", exc)
        warnings.append(f"DXY engine unavailable: {exc}")

    csi_scores: dict[str, float] = {}
    csi_ranked: list[str] = []
    usd_rank = -1

    try:
        if csi_provider is None:
            from quant.fx.currency_strength import CurrencyStrengthProvider
            csi_provider = CurrencyStrengthProvider()
        csi = csi_provider.get_strength()
        csi_scores = csi.scores
        csi_ranked = csi.ranked
        usd_rank = csi.usd_rank
    except Exception as exc:
        logger.warning("fx_intelligence_snapshot: CSI provider failed: %s", exc)
        warnings.append(f"CSI unavailable: {exc}")

    return FXIntelligenceSnapshot(
        usd_regime=usd_regime,
        usd_score=usd_score,
        usd_emoji=usd_emoji,
        dxy_price=dxy_price,
        dxy_change_1d=dxy_1d,
        dxy_change_1w=dxy_1w,
        dxy_change_1m=dxy_1m,
        rsi_14=rsi_14,
        above_sma20=above_20,
        above_sma50=above_50,
        above_sma200=above_200,
        reasoning=reasoning,
        warnings=warnings,
        csi_scores=csi_scores,
        csi_ranked=csi_ranked,
        usd_rank=usd_rank,
        source=source,
        as_of=as_of,
        computed_at=datetime.now(tz=timezone.utc).isoformat(),
    )
