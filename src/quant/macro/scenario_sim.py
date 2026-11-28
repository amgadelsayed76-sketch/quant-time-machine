"""Scenario Simulator — QTM v1.3.0.

Runs "what-if" macro scenarios through the Fed Policy + Regime engines
and estimates equity impacts using the StockImpactEngine.

IS_PAPER=True | EXECUTION_BLOCKED=True | READ_ONLY=True

Predefined Scenarios:
  1. HAWKISH_SURPRISE    — Fed hikes more than expected
  2. DOVISH_PIVOT        — Fed signals cuts earlier than expected
  3. INFLATION_SHOCK     — CPI comes in well above consensus
  4. DEFLATION_SCARE     — CPI comes in well below consensus
  5. RECESSION_SIGNAL    — Yield curve inverts further + NFP misses
  6. SOFT_LANDING        — Inflation falling + employment stable
  7. STAGFLATION_RISK    — Rising inflation + slowing growth
  8. CUSTOM              — User-defined scenario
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

PREDEFINED_SCENARIOS = {
    "HAWKISH_SURPRISE": {
        "description": "Fed hikes +50bps more than consensus",
        "factors": {"YIELD_10Y": +0.30, "DXY": +0.8, "VIX": +3.0},
        "cpi_surprise": None,
        "nfp_surprise": None,
        "ffr_change_bps": +50,
        "expected_regime": "TIGHTENING",
    },
    "DOVISH_PIVOT": {
        "description": "Fed signals 2+ cuts in next 6 months",
        "factors": {"YIELD_10Y": -0.40, "DXY": -1.2, "VIX": -4.0},
        "cpi_surprise": None,
        "nfp_surprise": None,
        "ffr_change_bps": -50,
        "expected_regime": "GOLDILOCKS",
    },
    "INFLATION_SHOCK": {
        "description": "CPI MoM beats by +0.4pp (large beat)",
        "factors": {"YIELD_10Y": +0.20, "DXY": +0.5, "VIX": +5.0},
        "cpi_surprise": +0.4,
        "nfp_surprise": None,
        "ffr_change_bps": 0,
        "expected_regime": "STAGFLATION",
    },
    "DEFLATION_SCARE": {
        "description": "CPI MoM misses by -0.3pp (large miss)",
        "factors": {"YIELD_10Y": -0.25, "DXY": -0.6, "VIX": +2.0},
        "cpi_surprise": -0.3,
        "nfp_surprise": None,
        "ffr_change_bps": 0,
        "expected_regime": "RECOVERY",
    },
    "RECESSION_SIGNAL": {
        "description": "Yield curve inverts + NFP misses by -150k",
        "factors": {"YIELD_10Y": -0.50, "DXY": +0.3, "VIX": +10.0},
        "cpi_surprise": None,
        "nfp_surprise": -150,
        "ffr_change_bps": 0,
        "expected_regime": "RECESSION",
    },
    "SOFT_LANDING": {
        "description": "CPI falls to 2.5% + NFP solid + Fed on hold",
        "factors": {"YIELD_10Y": -0.10, "DXY": -0.3, "VIX": -3.0},
        "cpi_surprise": -0.1,
        "nfp_surprise": +50,
        "ffr_change_bps": 0,
        "expected_regime": "GOLDILOCKS",
    },
    "STAGFLATION_RISK": {
        "description": "CPI re-accelerates + GDP growth below 1%",
        "factors": {"YIELD_10Y": +0.15, "DXY": +0.2, "VIX": +6.0},
        "cpi_surprise": +0.2,
        "nfp_surprise": -50,
        "ffr_change_bps": +25,
        "expected_regime": "STAGFLATION",
    },
}


@dataclass
class ScenarioResult:
    """Full simulation result for one scenario."""
    scenario_name: str
    description: str
    expected_regime: str
    factor_moves: dict[str, float]      # factor → estimated move
    ticker_impacts: dict[str, float]    # ticker → estimated return pct
    regime_shift: Optional[str] = None  # from → to
    probability_label: str = "HYPOTHETICAL"  # always HYPOTHETICAL (no priors)
    high_impact_tickers: list[str] = field(default_factory=list)   # |return| > 2%
    warnings: list[str] = field(default_factory=list)
    computed_at: str = field(
        default_factory=lambda: datetime.now(tz=timezone.utc).isoformat()
    )

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}

    def summary_table(self) -> pd.DataFrame:
        """Return a DataFrame of ticker → estimated return."""
        if not self.ticker_impacts:
            return pd.DataFrame()
        rows = [{"ticker": t, "est_return_pct": round(r, 2)}
                for t, r in sorted(self.ticker_impacts.items(),
                                    key=lambda x: x[1], reverse=True)]
        return pd.DataFrame(rows)


class ScenarioSimulator:
    """Run macro scenarios through the QTM impact stack.

    Usage
    -----
    sim = ScenarioSimulator(impact_engine=StockImpactEngine(...))
    result = sim.run("INFLATION_SHOCK")
    result = sim.run_custom(
        name="Fed Cuts 100bps",
        factors={"YIELD_10Y": -0.5, "DXY": -1.0},
        tickers=["NVDA", "AAPL"]
    )
    """

    def __init__(self, impact_engine=None) -> None:
        self._engine = impact_engine

    def run(
        self,
        scenario_name: str,
        tickers: Optional[list[str]] = None,
    ) -> ScenarioResult:
        """Run a predefined scenario."""
        name = scenario_name.upper()
        if name not in PREDEFINED_SCENARIOS:
            raise KeyError(
                f"Unknown scenario '{name}'. Available: {sorted(PREDEFINED_SCENARIOS)}"
            )
        spec = PREDEFINED_SCENARIOS[name]
        return self._simulate(
            scenario_name=name,
            description=spec["description"],
            factor_moves=spec["factors"],
            expected_regime=spec["expected_regime"],
            tickers=tickers,
        )

    def run_custom(
        self,
        name: str,
        factors: dict[str, float],
        description: str = "Custom scenario",
        expected_regime: str = "UNKNOWN",
        tickers: Optional[list[str]] = None,
    ) -> ScenarioResult:
        """Run a user-defined scenario."""
        return self._simulate(
            scenario_name=name,
            description=description,
            factor_moves=factors,
            expected_regime=expected_regime,
            tickers=tickers,
        )

    def _simulate(
        self,
        scenario_name: str,
        description: str,
        factor_moves: dict[str, float],
        expected_regime: str,
        tickers: Optional[list[str]] = None,
    ) -> ScenarioResult:
        warnings: list[str] = []
        ticker_impacts: dict[str, float] = {}

        if self._engine is None:
            warnings.append("No StockImpactEngine provided — impact estimates unavailable")
            return ScenarioResult(
                scenario_name=scenario_name,
                description=description,
                expected_regime=expected_regime,
                factor_moves=factor_moves,
                ticker_impacts={},
                warnings=warnings,
            )

        # Get tickers from engine if not specified
        if tickers is None:
            tickers = list(self._engine._price_cache.keys())

        for ticker in tickers:
            total_impact = 0.0
            factor_count = 0
            for factor, move in factor_moves.items():
                try:
                    est = self._engine.estimate_impact(
                        ticker=ticker,
                        factor=factor,
                        factor_move=move,
                        scenario_name=scenario_name,
                    )
                    if est.confidence in ("HIGH", "MEDIUM"):
                        total_impact += est.estimated_return
                        factor_count += 1
                except Exception as exc:
                    logger.warning("Impact estimate failed %s/%s: %s", ticker, factor, exc)

            if factor_count > 0:
                ticker_impacts[ticker] = round(total_impact, 3)
            else:
                # No reliable estimates
                ticker_impacts[ticker] = 0.0

        high_impact = [t for t, r in ticker_impacts.items() if abs(r) >= 2.0]

        return ScenarioResult(
            scenario_name=scenario_name,
            description=description,
            expected_regime=expected_regime,
            factor_moves=factor_moves,
            ticker_impacts=ticker_impacts,
            high_impact_tickers=high_impact,
            warnings=warnings,
        )

    def run_all_predefined(
        self,
        tickers: Optional[list[str]] = None,
    ) -> dict[str, ScenarioResult]:
        """Run all 7 predefined scenarios and return a dict of results."""
        return {name: self.run(name, tickers=tickers)
                for name in PREDEFINED_SCENARIOS}

    @staticmethod
    def list_scenarios() -> list[dict]:
        """Return a list of predefined scenario names and descriptions."""
        return [
            {"name": k, "description": v["description"], "expected_regime": v["expected_regime"]}
            for k, v in PREDEFINED_SCENARIOS.items()
        ]
