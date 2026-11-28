"""Pydantic models for FX / DXY Intelligence — QTM v1.2.0.

IS_PAPER=True | EXECUTION_BLOCKED=True | READ_ONLY=True
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field

IS_PAPER = True
EXECUTION_BLOCKED = True
READ_ONLY = True

# ── DXY Regime ─────────────────────────────────────────────────────────────────

class DXYRegime(BaseModel):
    """Classification of the current USD trend regime."""
    regime: str                     # STRONG_BULLISH / MODERATE_BULLISH / NEUTRAL / MODERATE_BEARISH / STRONG_BEARISH
    score: float                    # -2.0 (very bearish) .. +2.0 (very bullish)
    dxy_price: Optional[float]
    dxy_change_1d: Optional[float]
    dxy_change_1w: Optional[float]
    dxy_change_1m: Optional[float]
    rsi_14: Optional[float]
    above_sma20: Optional[bool]
    above_sma50: Optional[bool]
    above_sma200: Optional[bool]
    atr_pct: Optional[float]
    source: str
    as_of: Optional[str]            # ISO timestamp of last data
    reasoning: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    computed_at: datetime = Field(default_factory=datetime.utcnow)


# ── Currency Pair ───────────────────────────────────────────────────────────────

class CurrencyPairSnapshot(BaseModel):
    """Latest price and momentum for a single FX pair."""
    pair: str
    price: Optional[float]
    change_1d_pct: Optional[float]
    change_1w_pct: Optional[float]
    change_1m_pct: Optional[float]
    rsi_14: Optional[float]
    above_sma20: Optional[bool]
    sma20: Optional[float]
    source: str
    as_of: Optional[str]
    stale: bool = False


# ── Currency Strength ───────────────────────────────────────────────────────────

class CurrencyStrengthSnapshot(BaseModel):
    """Relative strength of each currency (0–100 scale)."""
    scores: dict[str, float]        # {'USD': 72.1, 'EUR': 44.3, ...}
    ranked: list[str]               # strongest first
    usd_rank: int
    methodology: str
    as_of: Optional[str]
    computed_at: datetime = Field(default_factory=datetime.utcnow)


# ── Correlation Cell ────────────────────────────────────────────────────────────

class CorrelationCell(BaseModel):
    """Correlation between DXY and one equity for one lookback window."""
    ticker: str
    window: int                     # bars (20/60/120/252)
    pearson: Optional[float]
    spearman: Optional[float]
    beta_to_dxy: Optional[float]
    r_squared: Optional[float]
    n_obs: int
    p_value: Optional[float]
    significant: Optional[bool]     # p < 0.05


class RollingCorrelation(BaseModel):
    """Time-series of rolling correlation values."""
    ticker: str
    window: int
    dates: list[str]                # ISO date strings
    values: list[Optional[float]]   # one per date


class LaggedCorrelation(BaseModel):
    """Correlation at various lags (0 = same day, 1 = DXY today vs stock tomorrow)."""
    ticker: str
    lags: list[int]                 # e.g. [-2,-1,0,1,2,3,5]
    pearson_by_lag: list[Optional[float]]
    best_lag: Optional[int]
    best_pearson: Optional[float]


# ── Stock DXY Exposure ──────────────────────────────────────────────────────────

class StockDXYExposure(BaseModel):
    """Full DXY impact summary for one stock."""
    ticker: str
    sector: Optional[str]
    exposure_label: str             # Positive / Negative / Neutral / Unstable / Insufficient Data
    exposure_score: float           # -1.0 (strong negative) .. +1.0 (strong positive)
    correlations: list[CorrelationCell]
    rolling: Optional[RollingCorrelation]
    lagged: Optional[LaggedCorrelation]
    scenario_impact: dict[str, Optional[float]]  # 'dxy_up_1pct' -> expected_equity_pct
    data_start: Optional[str]
    data_end: Optional[str]
    n_bars: int
    warnings: list[str] = Field(default_factory=list)
    computed_at: datetime = Field(default_factory=datetime.utcnow)


# ── Sector Impact ───────────────────────────────────────────────────────────────

class SectorDXYImpact(BaseModel):
    """Aggregate DXY impact for a sector."""
    sector: str
    avg_exposure_score: float
    tickers: list[str]
    regime_sensitivity: str         # High / Medium / Low / Mixed
    historical_note: str


# ── DXY Scenario ───────────────────────────────────────────────────────────────

class DXYScenario(BaseModel):
    """Expected equity impact under a DXY move scenario."""
    scenario_name: str              # e.g. 'dxy_up_2pct'
    dxy_move_pct: float
    stock_impacts: dict[str, Optional[float]]  # ticker -> expected_pct
    sector_impacts: dict[str, Optional[float]]
    confidence: str                 # High / Medium / Low
    methodology: str
    caveats: list[str] = Field(default_factory=list)


# ── Full FX Intelligence Report ─────────────────────────────────────────────────

class FXIntelligenceReport(BaseModel):
    """Complete USD & FX cross-market intelligence snapshot."""
    dxy_regime: DXYRegime
    pairs: list[CurrencyPairSnapshot]
    currency_strength: CurrencyStrengthSnapshot
    stock_exposures: list[StockDXYExposure]
    sector_impacts: list[SectorDXYImpact]
    scenarios: list[DXYScenario]
    data_sources: dict[str, Any]
    generated_at: datetime = Field(default_factory=datetime.utcnow)
    warnings: list[str] = Field(default_factory=list)
