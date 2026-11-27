# QUANT TIME MACHINE — CLAUDE.md

## Project Purpose
A professional-grade quantitative research platform for US and UAE equity markets.
Covers data ingestion, technical analysis, smart money concepts, Monte Carlo simulation,
backtesting with walk-forward validation, risk management, and portfolio monitoring.

---

## Markets
- **US Equities**: NYSE and NASDAQ (daily research data from `data/raw` CSV files; live API = Alpaca, keys required)
- **UAE Equities**: ADX / DFM (CSV files in `data/raw`; see "UAE data" below — the ADX MCP provider is still a stub)

## Data Sources
| Source | Purpose |
|--------|---------|
| `data/raw` CSV (`python -m quant.data.yahoo`) | Daily US research history (Yahoo chart API, split-adjusted); EMPOWER.AE works, FERTIGLB/ALPHADHABI return 404 |
| Alpaca | Live US API provider (primary since 2026-11-15), paper trading, options data — needs keys |
| Massive API | **Unverified, not used** (2026-11-15: `api.massivedata.io` does not resolve in DNS). Kept registered, not primary |
| ADX MCP | **Stub** (`NotImplementedError`); UAE prices/history come from IBKR / TradingView in chat, not from this package |
| SEC EDGAR | US regulatory filings (10-K, 10-Q, 8-K) — client exists, untested |

### UAE data (decision 2026-11-15)
IBKR is tested first for ADX/DFM symbols; a verified CSV in `data/raw` is the fallback; Yahoo is not a primary
source for ADX until its coverage and accuracy are checked. UAE session = Mon-Fri 09:30-15:00 UAE time.

## Timeframes Supported
1m · 5m · 15m · 1h · 4h · Daily · Weekly · Monthly

---

## Engines
1. **Market Data Engine** — `src/quant/data/`
2. **Technical Analysis Engine** — `src/quant/indicators/`
3. **Smart Money Engine** — `src/quant/smart_money/`
4. **Order Blocks & Liquidity Engine** — `src/quant/smart_money/`
5. **Support & Resistance Engine** — `src/quant/levels/` — **NOT a decision reference** (owner's decision 2026-11-15, MP-015): the reference for support/resistance is the `trader-levels` skill (`trader/levels.json`). This engine serves simulation/backtests; `python -m quant.levels.consensus SYMBOL…` (read-only) flags `no_consensus` when it disagrees with the reference. Do not present its levels as a second opinion.
6. **Monte Carlo Engine** (10,000 simulations) — `src/quant/simulation/monte_carlo.py`
7. **Historical Bootstrap Engine** — `src/quant/simulation/bootstrap.py`
8. **Regime-Based Simulation** — `src/quant/simulation/regime.py`
9. **Backtesting Engine** — `src/quant/backtesting/`
10. **Risk Management Engine** — `src/quant/risk/`
11. **Portfolio Monitoring Engine** — `src/quant/portfolio/`

---

## Indicators
- **Trend**: EMA 20/50/100/200, MACD, ADX
- **Momentum**: RSI, Stochastic, ROC
- **Volatility**: ATR, Bollinger Bands, Historical Volatility
- **Volume**: VWAP, Volume Profile, OBV
- **Levels**: Fibonacci retracement and extension

## Smart Money Concepts
BOS (Break of Structure) · CHoCH (Change of Character) · FVG (Fair Value Gap)
· Bullish/Bearish Order Blocks · Liquidity Sweeps · Equal Highs/Lows · Premium/Discount Zones

---

## Monte Carlo Specification
- Minimum **10,000 paths** per simulation
- Preserves historical volatility and autocorrelation (block bootstrap)
- Block bootstrap + regime-conditioned models
- Outputs: target-first probability, stop-first probability, expected R, drawdown CIs
- Saves random seed and all parameters for reproducibility
- Supports intraday, daily, weekly, monthly granularity

## Backtesting Specification
- Walk-forward validation (mandatory before any live consideration)
- Out-of-sample testing (minimum 30% of data)
- Transaction costs and slippage modelling
- No lookahead bias — `shift(1)` rule enforced by `tests/test_no_lookahead.py`
- Strategy comparison framework
- Required metrics: Sharpe, Sortino, Profit Factor, Win Rate, Max Drawdown, CAGR

---

## Time Machine Simulation Rules (fixed — full text in `.claude/rules/time-machine-simulation.md`)
1. Every simulation has a saved seed (reproducible). 2. No candle that was unavailable at the entry decision
(`as_of`). 3. Target and stop touched inside one candle: finer data if available, otherwise stop first.
4. Costs and slippage always included (frictionless only as a labelled diagnostic).
5. Always show confidence intervals / uncertainty, never the probability alone.

## Monitoring & Oversight — Weekly Review
Part of the system, not a one-off: `src/quant/review/` (config in `config/monitoring.yaml`).
- Run: `python -m quant.review --refresh` (weekly, Monday 15:40 Asia/Dubai - after the ADX/DFM close, moved from 10:00 on 2026-11-15; never on Saturday/Sunday). Writes
  `reports/weekly/<date>.json` (machine baseline) and `<date>.md` (Arabic report); dashboard page "Weekly Review".
- Measures: data freshness/gaps/coverage (US + ADX), Monte Carlo integrity and calibration, order block /
  sweep / support-resistance behaviour (as excess over the symbol's own drift), walk-forward out-of-sample
  metrics with bootstrap CIs, commission/slippage sensitivity, look-ahead truncation test on real data.
- Compares with the most recent earlier report; a change is "real" only beyond `noise_sigma` standard errors.
- Exit code 1 when an integrity check fails (Monte Carlo < 10,000 paths, seed not reproducible, probabilities
  not summing to 1, look-ahead violation) — treat as a blocker before trusting any other number.
- Missing data (e.g. ADX CSVs) is reported as a partial review; never fill or invent numbers.
- Read-only: the review never places, suggests or schedules orders, and gives no buy/sell recommendation.

## Rules Claude Must Follow

### Data Quality (load `.claude/rules/data-quality.md`)
- Never fabricate market data
- Validate OHLCV integrity on every load
- Report missing or delayed data explicitly

### Research Standards (load `.claude/rules/quantitative-research.md`)
- Minimum 30 trades for statistical significance
- Walk-forward validation mandatory
- No overfitting: max 1 parameter per 10 in-sample trades

### Risk Management (load `.claude/rules/risk-management.md`)
- Three-part entry: 3 equal parts, next part after ~20% drop
- Maximum 1% portfolio risk per trade
- Halt new entries if portfolio drawdown > 20%

### Trading Safety
- **No automatic live orders under any circumstances**
- Paper trading only (Alpaca sandbox)
- Any live trading integration requires explicit user approval in writing

### Credentials
- All API keys in `.env` (never hardcoded, never logged)
- `.env` is git-ignored

---

## Directory Layout
```
src/quant/
├── models/          ← Pydantic data models (OHLCV, Trade, Position, SimResult…)
├── data/            ← Data engines (massive, alpaca, adx_mcp, edgar, normalizer)
├── indicators/      ← Technical indicators (trend, momentum, volatility, volume)
├── smart_money/     ← SMC (bos_choch, order_blocks, liquidity, fvg)
├── levels/          ← S/R and Fibonacci levels
├── simulation/      ← Monte Carlo, bootstrap, regime simulation
├── backtesting/     ← Engine, walk-forward, metrics
├── risk/            ← Position sizing, drawdown, circuit breakers
├── portfolio/       ← Tracker, exposure, monitoring
└── config.py        ← Config loader (YAML + env)
```
