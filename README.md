# Quant Time Machine

Quantitative trading research system combining smart money analysis, Monte Carlo simulation, and rigorous backtesting.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env   # fill in your API keys
```

## Usage

```bash
# Run dashboard
streamlit run dashboard/app.py

# Run backtests
python -m quant.backtesting.engine --config config/strategies.yaml

# Run tests
pytest
```

## Structure

| Folder | Purpose |
|--------|---------|
| `src/quant/data/` | Data ingestion: Alpaca, ADX, Massive |
| `src/quant/smart_money/` | Order blocks, liquidity, BOS/CHoCH, FVG |
| `src/quant/simulation/` | Monte Carlo, bootstrap, scenario analysis |
| `src/quant/backtesting/` | Engine, walk-forward, metrics |
| `src/quant/risk/` | Position sizing, drawdown |
| `config/` | Markets, strategies, risk parameters |
| `dashboard/` | Streamlit UI |
| `reports/` | Generated research output |
