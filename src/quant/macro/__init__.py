"""QTM Macroeconomic Intelligence module — v1.3.0.

IS_PAPER=True | EXECUTION_BLOCKED=True | READ_ONLY=True

Sub-modules:
  fred_client       — FRED API (St. Louis Fed): 800k+ series, free key
  bls_client        — BLS JSON API v2: CPI, PPI, NFP, Unemployment
  bea_client        — BEA API: PCE, GDP (free key)
  treasury_client   — US Treasury: yields 2Y/5Y/10Y/30Y, breakevens
  fomc_calendar     — FOMC meeting dates, decisions, rate history
  oil_provider      — WTI/Brent/NatGas via yfinance + EIA inventory
  inflation_engine  — Inflation Surprise Engine: Actual − Consensus
  fed_policy        — Fed Policy Intelligence: HAWKISH..DOVISH scoring
  stock_impact      — Macro→Equity impact for specific tickers
  event_study       — Event Study Engine: 9 time windows
  regime_detector   — Macro Regime Detection: 8 classifications
  scenario_sim      — Scenario Simulator
  data_integrity    — Freshness, staleness, alignment validation
"""
IS_PAPER = True
EXECUTION_BLOCKED = True
READ_ONLY = True
