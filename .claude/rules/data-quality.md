# Data Quality Rules

## No Lookahead Bias
- Always `shift(1)` signals before comparing with forward prices
- Never use `Close` of bar N to decide entry at bar N — entry is at Open of bar N+1
- Use `test_no_lookahead.py` to verify every new signal

## Data Validation
- Check for NaN/inf before any calculation; raise on unexpected nulls
- Validate OHLCV: High >= Low, High >= Open, High >= Close, Low <= Open, Low <= Close, Volume >= 0
- Log the date range and row count whenever a dataset is loaded

## Caching
- Cache raw downloads in `data/cache/` keyed by (symbol, timeframe, date_range)
- Never overwrite a valid cache entry — append with a new key instead
- Processed data goes to `data/processed/` — always reproducible from raw

## Sources
- Alpaca: US equities and crypto (intraday + daily)
- ADX MCP: Abu Dhabi Exchange (UAE equities)
- Massive: alternative data (sentiment, flow)
