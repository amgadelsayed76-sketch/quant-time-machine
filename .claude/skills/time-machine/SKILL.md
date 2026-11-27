# Skill: Time Machine (What-If Simulation)

Answers "what would have happened if…" questions using historical replay and Monte Carlo.

## Steps
1. Define scenario parameters (entry date, price, strategy rules)
2. Fetch historical data for the full scenario window
3. Run deterministic replay via `src/quant/backtesting/engine.py`
4. Run Monte Carlo paths via `src/quant/simulation/monte_carlo.py` (min 1000 paths)
5. Run bootstrap simulation via `src/quant/simulation/bootstrap.py`
6. Run scenario stress tests via `src/quant/simulation/scenarios.py`
7. Report: equity curve, drawdown, Sharpe, 5th/50th/95th percentile outcomes
