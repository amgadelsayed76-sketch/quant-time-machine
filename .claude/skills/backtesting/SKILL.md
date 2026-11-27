# Skill: Backtesting

Runs a strategy backtest with walk-forward validation and full metrics reporting.

## Steps
1. Load strategy config from `config/strategies.yaml`
2. Validate no-lookahead (run `tests/test_no_lookahead.py`)
3. Split data: 70% in-sample, 30% out-of-sample
4. Run in-sample backtest via `src/quant/backtesting/engine.py`
5. Optimize parameters (max 1 param per 10 trades)
6. Run walk-forward via `src/quant/backtesting/walk_forward.py`
7. Apply best params to out-of-sample data (no re-optimization)
8. Compute metrics via `src/quant/backtesting/metrics.py`
9. Save report to `reports/`

## Required Output Metrics
CAGR, Sharpe, Max Drawdown, Win Rate, Profit Factor, # Trades
