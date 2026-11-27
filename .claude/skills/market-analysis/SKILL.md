# Skill: Market Analysis

Performs multi-timeframe market analysis: trend, momentum, volatility, sector rotation.

## Steps
1. Load config/markets.yaml for the target symbol
2. Fetch OHLCV data via `src/quant/data/`
3. Compute trend indicators (EMA, MACD) from `src/quant/indicators/trend.py`
4. Compute momentum indicators (RSI, Stochastic) from `src/quant/indicators/momentum.py`
5. Compute volatility (ATR, Bollinger Bands) from `src/quant/indicators/volatility.py`
6. Identify key support/resistance from `src/quant/levels/support_resistance.py`
7. Output: trend direction, momentum state, volatility regime, nearest S/R levels
