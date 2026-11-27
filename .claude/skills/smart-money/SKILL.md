# Skill: Smart Money Analysis

Identifies institutional footprints: order blocks, liquidity sweeps, BOS/CHoCH, fair value gaps.

## Steps
1. Load swing highs/lows (use `src/quant/smart_money/bos_choch.py`)
2. Detect Break of Structure (BOS) and Change of Character (CHoCH)
3. Identify order blocks (`src/quant/smart_money/order_blocks.py`)
4. Map liquidity pools above/below key levels (`src/quant/smart_money/liquidity.py`)
5. Find unmitigated Fair Value Gaps (`src/quant/smart_money/fvg.py`)
6. Output: bias (bullish/bearish), nearest OB, FVG zones, liquidity targets
