"""Volume indicators: VWAP, Volume Profile, OBV."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


# ── VWAP ──────────────────────────────────────────────────────────────────────

def vwap(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    anchor: str = "session",
) -> pd.Series:
    """Volume-Weighted Average Price.

    anchor='session' resets at the start of each calendar day (intraday use).
    anchor='total'   computes a running VWAP over all bars (daily timeframe use).

    No lookahead: cumulative sum uses only past bars.
    """
    typical = (high + low + close) / 3
    tp_vol  = typical * volume

    if anchor == "total":
        cum_tp_vol = tp_vol.cumsum()
        cum_vol    = volume.cumsum()
        return (cum_tp_vol / cum_vol.replace(0, float("nan"))).rename("vwap")

    # Session anchor — reset each calendar date
    if hasattr(high.index, "date"):
        date_key = pd.Series(
            [d.date() for d in high.index], index=high.index
        )
        cum_tp_vol = tp_vol.groupby(date_key).cumsum()
        cum_vol    = volume.groupby(date_key).cumsum()
    else:
        cum_tp_vol = tp_vol.cumsum()
        cum_vol    = volume.cumsum()

    return (cum_tp_vol / cum_vol.replace(0, float("nan"))).rename("vwap")


def vwap_bands(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    n_std: float = 1.0,
) -> pd.DataFrame:
    """VWAP with upper/lower standard-deviation bands (anchored VWAP bands)."""
    vw = vwap(high, low, close, volume, anchor="total")
    typical = (high + low + close) / 3
    cum_vol = volume.cumsum().replace(0, float("nan"))
    # Volume-weighted variance of the typical price over the running window:
    #   sum(v * tp^2) / sum(v) - vwap^2        (MP-024: the old code weighted by price*volume, which
    #   inflated the band width by about sqrt(price), e.g. x12.8 at a price of 164)
    variance = (volume * typical ** 2).cumsum() / cum_vol - vw ** 2
    std = np.sqrt(variance.clip(lower=0.0))
    return pd.DataFrame({
        "vwap":        vw,
        "vwap_upper":  vw + n_std * std,
        "vwap_lower":  vw - n_std * std,
    }, index=close.index)


# ── OBV ───────────────────────────────────────────────────────────────────────

def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """On-Balance Volume — cumulative sum adding/subtracting volume by price direction.

    Rising OBV + rising price = confirming trend.
    Rising OBV + falling price = bullish divergence.
    """
    direction = np.sign(close.diff()).fillna(0)
    return (direction * volume).cumsum().rename("obv")


def obv_divergence(close: pd.Series, volume: pd.Series, lookback: int = 10) -> pd.DataFrame:
    """Detect bullish/bearish OBV divergence."""
    o = obv(close, volume)
    price_lower_low   = close < close.shift(lookback)
    obv_higher_low    = o > o.shift(lookback)
    price_higher_high = close > close.shift(lookback)
    obv_lower_high    = o < o.shift(lookback)
    return pd.DataFrame({
        "obv_bull_div": price_lower_low & obv_higher_low,
        "obv_bear_div": price_higher_high & obv_lower_high,
    }, index=close.index)


# ── Volume Profile ────────────────────────────────────────────────────────────

@dataclass
class VolumeProfile:
    """Point of Control, Value Area High/Low, and full volume distribution."""
    poc: float
    vah: float
    val: float
    bins: np.ndarray
    volumes: np.ndarray
    value_area_pct: float = 0.70

    @property
    def is_above_poc(self) -> bool:
        return self.poc > 0

    def price_in_value_area(self, price: float) -> bool:
        return self.val <= price <= self.vah


def volume_profile(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    n_bins: int = 50,
    value_area_pct: float = 0.70,
) -> VolumeProfile:
    """Compute Volume Profile for the full price range in the given Series.

    Returns:
        poc  — Price level with highest traded volume (Point of Control)
        vah  — Value Area High (top of area containing value_area_pct of volume)
        val  — Value Area Low
        bins — price bin edges
        volumes — volume per bin
    """
    price_min = low.min()
    price_max = high.max()
    bin_edges = np.linspace(price_min, price_max, n_bins + 1)
    bin_vols  = np.zeros(n_bins)

    typical = (high + low + close) / 3
    for i in range(n_bins):
        mask = (typical >= bin_edges[i]) & (typical < bin_edges[i + 1])
        bin_vols[i] = volume[mask].sum()

    poc_idx = int(np.argmax(bin_vols))
    poc = float((bin_edges[poc_idx] + bin_edges[poc_idx + 1]) / 2)

    # Value area: start at POC, expand outward until value_area_pct is captured
    total_vol = bin_vols.sum()
    target    = total_vol * value_area_pct
    va_up     = poc_idx
    va_down   = poc_idx
    va_vol    = bin_vols[poc_idx]

    while va_vol < target and (va_down > 0 or va_up < n_bins - 1):
        up_vol   = bin_vols[va_up + 1]   if va_up   < n_bins - 1 else 0.0
        down_vol = bin_vols[va_down - 1] if va_down  > 0          else 0.0
        if up_vol >= down_vol:
            va_up  += 1
            va_vol += up_vol
        else:
            va_down -= 1
            va_vol  += down_vol

    vah = float((bin_edges[va_up]     + bin_edges[va_up + 1])     / 2)
    val = float((bin_edges[va_down]   + bin_edges[va_down + 1])   / 2)

    return VolumeProfile(
        poc=poc, vah=vah, val=val,
        bins=bin_edges, volumes=bin_vols,
        value_area_pct=value_area_pct,
    )
