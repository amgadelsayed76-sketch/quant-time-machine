"""Technical Analysis Engine — computes all indicators in a single pass."""
from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from quant.indicators import momentum as mom
from quant.indicators import trend as tr
from quant.indicators import volatility as vol
from quant.indicators import volume as vol_ind

logger = logging.getLogger(__name__)

# Minimum bars required before any indicator value is meaningful
MIN_BARS: dict[str, int] = {
    "ema20":   20,  "ema50":  50,  "ema100": 100, "ema200": 200,
    "macd":    35,
    "adx":     28,
    "rsi":     14,
    "stoch":   17,
    "atr":     14,
    "bb":      20,
    "hv20":    20,
    "vwap":     1,
    "obv":      1,
}


class TechnicalAnalysisEngine:
    """Compute a full indicator suite on an OHLCV DataFrame.

    Usage:
        engine = TechnicalAnalysisEngine()
        df_enriched = engine.compute(df)

    The returned DataFrame has all original columns plus indicator columns.
    No signal column uses future data — all indicators are strictly causal.
    """

    def __init__(
        self,
        ema_periods: list[int] | None = None,
        rsi_period: int = 14,
        atr_period: int = 14,
        bb_period: int = 20,
        macd_fast: int = 12,
        macd_slow: int = 26,
        macd_signal: int = 9,
        stoch_k: int = 14,
        stoch_d: int = 3,
        hv_period: int = 20,
        vwap_anchor: str = "total",
        volume_profile_bins: int = 50,
    ) -> None:
        self.ema_periods      = ema_periods or [20, 50, 100, 200]
        self.rsi_period       = rsi_period
        self.atr_period       = atr_period
        self.bb_period        = bb_period
        self.macd_fast        = macd_fast
        self.macd_slow        = macd_slow
        self.macd_signal      = macd_signal
        self.stoch_k          = stoch_k
        self.stoch_d          = stoch_d
        self.hv_period        = hv_period
        self.vwap_anchor      = vwap_anchor
        self.volume_profile_bins = volume_profile_bins

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add all indicator columns to df and return it.

        Input df must have columns: open, high, low, close, volume.
        All column names lowercase.
        """
        df = df.copy()
        self._validate(df)

        c = df["close"]
        h = df["high"]
        l = df["low"]
        v = df["volume"]

        # Trend
        for period in self.ema_periods:
            df[f"ema{period}"] = tr.ema(c, period)
        df[["adx", "plus_di", "minus_di"]] = tr.adx(h, l, c, 14)
        macd_df = tr.macd(c, self.macd_fast, self.macd_slow, self.macd_signal)
        df[["macd", "macd_signal", "macd_hist"]] = macd_df

        # Momentum
        df[f"rsi{self.rsi_period}"] = mom.rsi(c, self.rsi_period)
        stoch_df = mom.stochastic(h, l, c, self.stoch_k, self.stoch_d)
        df[["stoch_k", "stoch_d"]] = stoch_df
        df["roc10"] = mom.roc(c, 10)

        # Volatility
        df[f"atr{self.atr_period}"] = vol.atr(h, l, c, self.atr_period)
        df[f"atr{self.atr_period}_pct"] = vol.atr_pct(h, l, c, self.atr_period)
        bb_df = vol.bollinger_bands(c, self.bb_period)
        df[["bb_upper", "bb_mid", "bb_lower", "bb_width", "bb_pct_b"]] = bb_df
        df[f"hv{self.hv_period}"] = vol.historical_volatility(c, self.hv_period)

        # Volume
        df["vwap"] = vol_ind.vwap(h, l, c, v, anchor=self.vwap_anchor)
        df["obv"]  = vol_ind.obv(c, v)

        # Derived signals (shifted — no lookahead)
        df["above_ema200"] = (c > df.get("ema200", tr.ema(c, 200))).astype(int)
        df["rsi_oversold"] = (df[f"rsi{self.rsi_period}"] < 30).astype(int)
        df["rsi_overbought"] = (df[f"rsi{self.rsi_period}"] > 70).astype(int)

        logger.debug("TechnicalAnalysisEngine: computed %d indicators on %d bars",
                     len(df.columns), len(df))
        return df

    def compute_minimal(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute only RSI, ATR, EMA20/50/200 (fast path for scanners)."""
        df = df.copy()
        self._validate(df)
        c, h, l, v = df["close"], df["high"], df["low"], df["volume"]
        df["ema20"]  = tr.ema(c, 20)
        df["ema50"]  = tr.ema(c, 50)
        df["ema200"] = tr.ema(c, 200)
        df["rsi14"]  = mom.rsi(c, 14)
        df["atr14"]  = vol.atr(h, l, c, 14)
        df["vwap"]   = vol_ind.vwap(h, l, c, v, anchor=self.vwap_anchor)
        return df

    @staticmethod
    def _validate(df: pd.DataFrame) -> None:
        required = {"open", "high", "low", "close", "volume"}
        missing  = required - set(df.columns)
        if missing:
            raise ValueError(f"TechnicalAnalysisEngine: missing columns {missing}")
        if len(df) < 1:
            raise ValueError("TechnicalAnalysisEngine: empty DataFrame")


# Module-level singleton
_engine: TechnicalAnalysisEngine | None = None


def get_engine(**kwargs: Any) -> TechnicalAnalysisEngine:
    global _engine
    if _engine is None or kwargs:
        _engine = TechnicalAnalysisEngine(**kwargs)
    return _engine
