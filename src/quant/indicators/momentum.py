"""Momentum indicators: RSI, Stochastic, ROC."""
from __future__ import annotations

import pandas as pd


# ── RSI ───────────────────────────────────────────────────────────────────────

def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index (Wilder's smoothing — no lookahead).

    Returns 0–100.  Oversold < 30, overbought > 70.
    """
    delta = close.diff()
    gain  = delta.where(delta > 0, 0.0)
    loss  = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, float("nan"))
    out = 100 - (100 / (1 + rs))
    # MP-024: no losses in the window means RSI 100 (all gains), not NaN; no movement at all means 50.
    # Warm-up bars (avg_* still NaN) stay NaN.
    ready = avg_gain.notna() & avg_loss.notna()
    out = out.mask(ready & (avg_loss == 0.0) & (avg_gain > 0.0), 100.0)
    out = out.mask(ready & (avg_loss == 0.0) & (avg_gain == 0.0), 50.0)
    return pd.Series(out, index=close.index, name=f"rsi{period}")


def rsi_divergence(close: pd.Series, period: int = 14, lookback: int = 5) -> pd.DataFrame:
    """Detect bullish/bearish RSI divergence (price vs RSI direction mismatch).

    Returns DataFrame: bull_div, bear_div (bool).
    """
    r = rsi(close, period)
    price_lower_low = close < close.shift(lookback)
    rsi_higher_low  = r > r.shift(lookback)
    price_higher_high = close > close.shift(lookback)
    rsi_lower_high    = r < r.shift(lookback)

    return pd.DataFrame({
        "rsi_bull_div": price_lower_low & rsi_higher_low,
        "rsi_bear_div": price_higher_high & rsi_lower_high,
    }, index=close.index)


# ── Stochastic ────────────────────────────────────────────────────────────────

def stochastic(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    k_period: int = 14,
    d_period: int = 3,
    smooth_k: int = 3,
) -> pd.DataFrame:
    """Full Stochastic Oscillator (%K smoothed, %D signal).

    Returns: stoch_k, stoch_d.  Oversold < 20, overbought > 80.
    """
    lowest_low    = low.rolling(k_period, min_periods=k_period).min()
    highest_high  = high.rolling(k_period, min_periods=k_period).max()
    raw_k = 100 * (close - lowest_low) / (highest_high - lowest_low).replace(0, float("nan"))
    k = raw_k.rolling(smooth_k, min_periods=smooth_k).mean()
    d = k.rolling(d_period, min_periods=d_period).mean()
    return pd.DataFrame({"stoch_k": k, "stoch_d": d}, index=close.index)


# ── ROC ───────────────────────────────────────────────────────────────────────

def roc(close: pd.Series, period: int = 10) -> pd.Series:
    """Rate of Change (% momentum over *period* bars)."""
    return pd.Series(
        close.pct_change(period) * 100,
        index=close.index,
        name=f"roc{period}",
    )


# ── Composite momentum score ──────────────────────────────────────────────────

def momentum_score(
    close: pd.Series,
    high: pd.Series,
    low: pd.Series,
) -> pd.Series:
    """Composite 0–100 momentum score: average of normalised RSI, %K, ROC.

    Useful as a single-number summary for scanners.
    """
    r = rsi(close, 14)
    k = stochastic(high, low, close)["stoch_k"]
    r_norm = r / 100 * 100
    k_norm = k
    roc_raw = roc(close, 10)
    roc_norm = roc_raw.clip(-20, 20) / 20 * 50 + 50
    return ((r_norm + k_norm + roc_norm) / 3).rename("momentum_score")
