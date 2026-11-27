# Quantitative Research Rules

## Strategy Development
- Every strategy must have a written hypothesis before coding begins
- Separate signal generation from execution logic
- Walk-forward validation is mandatory before any live consideration

## Backtesting Standards
Minimum metrics to report for every backtest:
- CAGR (Compound Annual Growth Rate)
- Sharpe Ratio (annualized, risk-free = 0)
- Max Drawdown (percentage and duration)
- Win Rate and Profit Factor
- Number of trades (must be statistically significant, >= 30)

## Monte Carlo
- Minimum 10,000 paths per simulation (CLAUDE.md spec; 1,000 was a stale draft value)
- Report 5th / 50th / 95th percentile outcomes
- Bootstrap from actual trade returns, not parametric distribution

## Overfitting Prevention
- Maximum 1 parameter per 10 trades in the in-sample set
- Out-of-sample test must be >= 30% of total data
- No re-optimization after seeing out-of-sample results
