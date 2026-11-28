"""QTM FX & Dollar Intelligence module — v1.2.0.

IS_PAPER=True | EXECUTION_BLOCKED=True | READ_ONLY=True

Sub-modules:
  dxy_provider      — DXY data (Yahoo primary + MT5 synthetic secondary)
  currency_strength — Currency strength index (CSI) for 8 majors
  dxy_impact        — DXY↔Equity correlation analysis
  dxy_signal_engine — USD regime classification + stock exposure scoring
  integration       — Bridge: MonteCarloEngine / RegimeDetection / RiskEngine
  data_integrity    — Freshness, alignment, freeze and cache expiry validation
"""
IS_PAPER = True
EXECUTION_BLOCKED = True
READ_ONLY = True
