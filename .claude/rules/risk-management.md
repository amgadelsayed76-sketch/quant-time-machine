# Risk Management Rules

## Position Sizing
- Default risk per trade: 1% of portfolio (configurable in config/risk.yaml)
- Maximum single position: 10% of portfolio
- Maximum sector exposure: 25% of portfolio
- A stop LEVEL is mandatory — never enter without a defined stop price as a monitoring reference
- Stop-loss ORDERS are never placed; the stop level is a reference line for alerts only (user's fixed rule 2026-11-14)

## Drawdown Controls
- Reduce position size by 50% when portfolio drawdown exceeds 10%
- Halt new entries when portfolio drawdown exceeds 20%
- Log every drawdown event to reports/

## Three-Part Entry
- Split every new entry into 3 equal parts
- Part 1: at signal price
- Part 2: if price falls ~20% from Part 1 entry
- Part 3: if price falls ~20% from Part 2 entry

## Reward:Risk Filter
- Minimum reward:risk ratio: 2.0 before any entry
- Target = nearest strong resistance; stop = below nearest support
- Do not adjust stop upward to manufacture a better R:R
