# Skill: Portfolio Analysis

Reviews current portfolio exposure, P&L, and risk metrics.

## Steps
1. Load positions via `src/quant/portfolio/tracker.py`
2. Compute exposure by asset, sector, currency via `src/quant/portfolio/exposure.py`
3. Check position size rules (max 10% single, max 25% sector)
4. Compute portfolio drawdown via `src/quant/risk/drawdown.py`
5. Flag any position breaching stop levels
6. Output: exposure table, P&L summary, drawdown status, risk alerts
