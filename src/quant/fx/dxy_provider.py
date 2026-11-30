"""DXY data provider — QTM v1.2.0.

Primary  : Yahoo Finance  DX-Y.NYB   (ICE official DXY)
Secondary: Synthetic DXY computed from MT5 FX rates (ICE-weighted basket)

IS_PAPER=True | EXECUTION_BLOCKED=True | READ_ONLY=True
"""
from __future__ import annotations

import logging
import math
import time
from datetime import date, datetime, timedelta, timezone
from typing import Optional

import pandas as pd

from quant.data.providers import YFinanceProvider
from quant.data.exceptions import DataUnavailableError
from quant.data.exceptions import DataQualityError as _NewDataQualityError

logger = logging.getLogger(__name__)

IS_PAPER = True
EXECUTION_BLOCKED = True
READ_ONLY = True

# ── ICE DXY basket weights (sum = 1.0) ─────────────────────────────────────────
# Source: ICE / Bloomberg methodology
ICE_WEIGHTS: dict[str, float] = {
    "EURUSD": 0.576,   # EUR — largest weight
    "USDJPY": 0.136,   # JPY (inverted)
    "GBPUSD": 0.119,   # GBP
    "USDCAD": 0.091,   # CAD (inverted)
    "USDSEK": 0.042,   # SEK (inverted)
    "USDCHF": 0.036,   # CHF (inverted)
}

# ICE DXY base index formula exponents (from the official specification)
# DXY = 50.14348112 × EURUSD^(-0.576) × USDJPY^(0.136) × GBPUSD^(-0.119)
#       × USDCAD^(0.091) × USDSEK^(0.042) × USDCHF^(0.036)
_ICE_MULTIPLIER = 50.14348112
_ICE_EXPONENTS: dict[str, float] = {
    "EURUSD": -0.576,  # EUR/USD — negative: rising EUR weakens USD
    "USDJPY": +0.136,  # USD/JPY — positive: rising USDJPY means stronger USD
    "GBPUSD": -0.119,
    "USDCAD": +0.091,
    "USDSEK": +0.042,
    "USDCHF": +0.036,
}

# ── Yahoo Finance ticker ────────────────────────────────────────────────────────
_YAHOO_DXY_TICKER = "DX-Y.NYB"
_YAHOO_MAX_STALENESS_HOURS = 72   # 3 days — DXY updates only during forex hours

# ── Data quality thresholds ─────────────────────────────────────────────────────
_MIN_BARS = 5
_MAX_NAN_PCT = 0.05
_FREEZE_THRESHOLD = 20   # consecutive identical closes = data freeze


class DataQualityError(RuntimeError):
    """Raised when DXY data fails quality checks."""


# ═══════════════════════════════════════════════════════════════════════════════
# DXYProvider — Yahoo Finance primary
# ═══════════════════════════════════════════════════════════════════════════════

class DXYProvider:
    """
    Fetches official ICE DXY via Yahoo Finance (DX-Y.NYB).

    Usage
    -----
    provider = DXYProvider()
    df = provider.get_history(period="1y")       # daily bars
    snap = provider.get_snapshot()               # latest close + derived stats
    """

    def __init__(self, ticker: str = _YAHOO_DXY_TICKER) -> None:
        self._ticker = ticker
        self._cache: dict[str, pd.DataFrame] = {}
        self._yf_provider = YFinanceProvider()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_history(
        self,
        period: str = "1y",
        interval: str = "1d",
        start: Optional[str] = None,
        end: Optional[str] = None,
        validate: bool = True,
    ) -> pd.DataFrame:
        """
        Return OHLCV DataFrame for the ICE DXY index.

        Parameters
        ----------
        period : str
            yfinance period string (e.g. '1y', '2y', '6mo', '5d').
            Ignored when ``start`` is given.
        interval : str
            Bar size: '1d' (default), '1h', '5m', etc.
        start : str, optional
            ISO date string 'YYYY-MM-DD' — overrides ``period``.
        end : str, optional
            ISO date string 'YYYY-MM-DD' — defaults to today.
        validate : bool
            Run data quality checks before returning.

        Returns
        -------
        pd.DataFrame
            Index: DatetimeIndex (UTC), Columns: open, high, low, close, volume
        """
        cache_key = f"{self._ticker}:{interval}:{period}:{start}:{end}"
        if cache_key in self._cache:
            logger.debug("DXYProvider: cache hit %s", cache_key)
            return self._cache[cache_key]

        logger.info("DXYProvider: fetching %s period=%s interval=%s", self._ticker, period, interval)

        try:
            df = self._yf_provider.fetch_ohlcv(
                symbol=self._ticker,
                interval=interval,
                period=period if not start else None,
                start=start,
                end=end,
            )
        except (_NewDataQualityError, DataUnavailableError) as exc:
            raise DataQualityError(f"Yahoo Finance fetch failed for {self._ticker}: {exc}") from exc

        if df is None or df.empty:
            raise DataQualityError(f"Yahoo Finance returned empty data for {self._ticker}")

        if validate:
            self._validate(df, source="yahoo")

        self._cache[cache_key] = df
        logger.info("DXYProvider: %d bars fetched for %s (%s)", len(df), self._ticker, interval)
        return df

    def get_snapshot(self) -> dict:
        """
        Return a dict with the latest DXY close price and derived stats.

        Returns
        -------
        dict with keys:
            price, change_1d_pct, change_1w_pct, change_1m_pct,
            rsi_14, sma20, sma50, sma200, above_sma20, above_sma50, above_sma200,
            atr_pct, source, as_of, stale
        """
        try:
            df = self.get_history(period="1y", interval="1d")
        except DataQualityError as exc:
            logger.warning("DXYProvider snapshot failed: %s", exc)
            return {"source": "yahoo", "error": str(exc)}

        return _compute_snapshot(df, source="yahoo")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalise(raw: pd.DataFrame) -> pd.DataFrame:
        """Standardise yfinance output to lowercase columns with UTC index."""
        df = raw.copy()
        df.columns = [c.lower() for c in df.columns]
        for col in ("dividends", "stock splits", "capital gains"):
            if col in df.columns:
                df = df.drop(columns=[col])
        if "volume" not in df.columns:
            df["volume"] = 0
        df.index = pd.to_datetime(df.index, utc=True)
        df.index.name = "datetime"
        # Ensure canonical column order
        for col in ("open", "high", "low", "close"):
            if col not in df.columns:
                raise DataQualityError(f"Missing column '{col}' in Yahoo DXY data")
        return df[["open", "high", "low", "close", "volume"]].sort_index()

    @staticmethod
    def _validate(df: pd.DataFrame, source: str) -> None:
        """Run quality checks. Raises DataQualityError on failure."""
        if len(df) < _MIN_BARS:
            raise DataQualityError(f"{source}: only {len(df)} bars — insufficient data")

        nan_pct = df["close"].isna().mean()
        if nan_pct > _MAX_NAN_PCT:
            raise DataQualityError(f"{source}: {nan_pct:.1%} NaN in close prices")

        # OHLC sanity
        bad = (df["high"] < df["low"]) | (df["high"] < df["close"]) | (df["low"] > df["close"])
        if bad.any():
            n = bad.sum()
            logger.warning("%s: %d bars with OHLC integrity failures", source, n)

        # Freeze detection (consecutive identical closes)
        consec = (df["close"].diff().fillna(1) == 0).astype(int)
        run_len = consec * (consec.groupby((consec != consec.shift()).cumsum()).cumcount() + 1)
        if run_len.max() >= _FREEZE_THRESHOLD:
            logger.warning("%s: data freeze detected — %d consecutive identical closes", source, run_len.max())

        # Staleness (last bar)
        last_ts = df.index[-1]
        age_h = (datetime.now(tz=timezone.utc) - last_ts).total_seconds() / 3600
        if age_h > _YAHOO_MAX_STALENESS_HOURS:
            logger.warning("%s: last DXY bar is %.1f hours old (threshold %dh)", source, age_h, _YAHOO_MAX_STALENESS_HOURS)


# ═══════════════════════════════════════════════════════════════════════════════
# SyntheticDXYProvider — computed from MT5 FX rates
# ═══════════════════════════════════════════════════════════════════════════════

class SyntheticDXYProvider:
    """
    Computes a synthetic DXY from MT5 FX pair data using the official ICE formula.

    The ICE DXY formula:
        DXY = 50.14348112 × EURUSD^(-0.576) × USDJPY^(0.136) × GBPUSD^(-0.119)
              × USDCAD^(0.091) × USDSEK^(0.042) × USDCHF^(0.036)

    This is faithful to ICE methodology and should track DX-Y.NYB closely
    after adjustment for the base date (Jan 1973 = 100).

    Usage
    -----
    provider = SyntheticDXYProvider()
    df = provider.get_synthetic_dxy(bars=200, timeframe="1d")
    info = provider.calibration_vs_yahoo()
    """

    def __init__(self) -> None:
        self._mt5_available: Optional[bool] = None

    def _check_mt5(self) -> bool:
        if self._mt5_available is None:
            try:
                import MetaTrader5 as mt5  # noqa: F401
                self._mt5_available = True
            except ImportError:
                self._mt5_available = False
        return self._mt5_available

    def get_synthetic_dxy(
        self,
        bars: int = 500,
        timeframe: str = "1d",
        validate: bool = True,
    ) -> pd.DataFrame:
        """
        Compute synthetic DXY series from MT5 FX rates.

        Returns
        -------
        pd.DataFrame
            Index: DatetimeIndex (UTC), Columns: dxy_synthetic, eurusd, usdjpy,
            gbpusd, usdcad, usdsek, usdchf
        """
        if not self._check_mt5():
            raise DataQualityError("MetaTrader5 package not available — cannot compute synthetic DXY")

        import MetaTrader5 as mt5

        if not mt5.initialize():
            err = mt5.last_error()
            raise DataQualityError(f"MT5 not connected: {err}")

        tf_map = {
            "1m":  mt5.TIMEFRAME_M1,
            "5m":  mt5.TIMEFRAME_M5,
            "15m": mt5.TIMEFRAME_M15,
            "1h":  mt5.TIMEFRAME_H1,
            "4h":  mt5.TIMEFRAME_H4,
            "1d":  mt5.TIMEFRAME_D1,
        }
        if timeframe not in tf_map:
            raise ValueError(f"Unsupported timeframe '{timeframe}' for MT5 synthetic DXY")

        tf = tf_map[timeframe]
        pair_frames: dict[str, pd.DataFrame] = {}

        for pair in ICE_WEIGHTS:
            rates = mt5.copy_rates_from_pos(pair, tf, 0, bars)
            if rates is None or len(rates) == 0:
                logger.warning("SyntheticDXY: no data for %s — will interpolate from last known", pair)
                pair_frames[pair] = pd.DataFrame()
                continue

            df_pair = pd.DataFrame(rates)
            df_pair["datetime"] = pd.to_datetime(df_pair["time"], unit="s", utc=True)
            df_pair = df_pair.set_index("datetime")["close"].rename(pair)
            pair_frames[pair] = df_pair

        # Build combined frame — inner join on shared timestamps
        frames = [v for v in pair_frames.values() if not (isinstance(v, pd.DataFrame) and v.empty)]
        if not frames:
            raise DataQualityError("SyntheticDXY: no FX pair data available from MT5")

        combined = pd.concat(frames, axis=1).dropna()

        # Identify missing pairs
        missing = [p for p in ICE_WEIGHTS if p not in combined.columns]
        if missing:
            logger.warning("SyntheticDXY: missing pairs %s — synthetic DXY will be approximated", missing)
            # Fill missing with last-known from Yahoo as fallback
            combined = self._fill_missing_pairs(combined, missing)

        if combined.empty:
            raise DataQualityError("SyntheticDXY: empty DataFrame after alignment")

        # Apply ICE formula
        combined["dxy_synthetic"] = _apply_ice_formula(combined)

        result = combined[["dxy_synthetic"] + [p.lower() for p in ICE_WEIGHTS if p.lower() in combined.columns]]

        if validate:
            _validate_synthetic(result)

        logger.info("SyntheticDXY: computed %d bars", len(result))
        return result

    def calibration_vs_yahoo(self, bars: int = 100) -> dict:
        """
        Compare synthetic DXY against Yahoo DX-Y.NYB to quantify tracking error.

        Returns
        -------
        dict with keys:
            pearson_corr, mean_diff, std_diff, tracking_error_pct,
            n_bars, verdict (ALIGNED / DIVERGING / UNCALIBRATED)
        """
        try:
            synth = self.get_synthetic_dxy(bars=bars, timeframe="1d", validate=False)
            yahoo_df = DXYProvider().get_history(period="1y", interval="1d", validate=False)
        except Exception as exc:
            return {"verdict": "UNCALIBRATED", "error": str(exc)}

        # Align on date
        synth_daily = synth["dxy_synthetic"].copy()
        synth_daily.index = synth_daily.index.normalize()
        yahoo_close = yahoo_df["close"].copy()
        yahoo_close.index = yahoo_close.index.normalize()

        merged = pd.DataFrame({"synth": synth_daily, "yahoo": yahoo_close}).dropna()

        if len(merged) < 20:
            return {"verdict": "UNCALIBRATED", "error": f"Only {len(merged)} aligned bars"}

        corr = merged["synth"].corr(merged["yahoo"])
        diff = merged["synth"] - merged["yahoo"]
        mean_diff = diff.mean()
        std_diff = diff.std()
        tracking_error_pct = (std_diff / merged["yahoo"].mean()) * 100

        if corr > 0.99 and tracking_error_pct < 1.0:
            verdict = "ALIGNED"
        elif corr > 0.95:
            verdict = "CLOSELY_TRACKING"
        elif corr > 0.90:
            verdict = "MODERATELY_TRACKING"
        else:
            verdict = "DIVERGING"

        return {
            "pearson_corr": round(corr, 4),
            "mean_diff": round(mean_diff, 3),
            "std_diff": round(std_diff, 3),
            "tracking_error_pct": round(tracking_error_pct, 2),
            "n_bars": len(merged),
            "verdict": verdict,
        }

    @staticmethod
    def _fill_missing_pairs(df: pd.DataFrame, missing: list[str]) -> pd.DataFrame:
        """Attempt to fill missing FX pairs from Yahoo Finance."""
        for pair in missing:
            ticker = f"{pair}=X"
            try:
                raw = yf.Ticker(ticker).history(period="2y", interval="1d", auto_adjust=True)
                if raw is not None and not raw.empty:
                    raw.index = pd.to_datetime(raw.index, utc=True).normalize()
                    df[pair] = raw["Close"].reindex(df.index)
                    logger.info("SyntheticDXY: filled %s from Yahoo", pair)
            except Exception:
                logger.warning("SyntheticDXY: could not fill %s", pair)
        return df.dropna()


# ═══════════════════════════════════════════════════════════════════════════════
# Combined DXY source — tries Yahoo first, falls back to synthetic
# ═══════════════════════════════════════════════════════════════════════════════

class CombinedDXYProvider:
    """
    Single entry-point for DXY data with automatic source selection.

    Priority:
    1. Yahoo Finance DX-Y.NYB (official ICE DXY)
    2. Synthetic from MT5 FX pairs (if Yahoo unavailable)
    """

    def __init__(self) -> None:
        self._yahoo = DXYProvider()
        self._synthetic = SyntheticDXYProvider()

    def get_history(self, period: str = "1y", interval: str = "1d") -> tuple[pd.DataFrame, str]:
        """
        Return (DataFrame, source) for DXY history.

        Returns
        -------
        tuple[pd.DataFrame, str]
            DataFrame with open/high/low/close columns and source label.
        """
        yahoo_exc: Exception | None = None
        try:
            df = self._yahoo.get_history(period=period, interval=interval)
            return df, "yahoo_dxy"
        except Exception as exc:
            logger.warning("CombinedDXY: Yahoo failed (%s), trying synthetic", exc)
            yahoo_exc = exc  # save before Python 3 deletes it at except-block exit

        try:
            synth = self._synthetic.get_synthetic_dxy(timeframe=interval)
            # Format synthetic to match OHLCV structure
            df = pd.DataFrame({
                "open":   synth["dxy_synthetic"],
                "high":   synth["dxy_synthetic"],
                "low":    synth["dxy_synthetic"],
                "close":  synth["dxy_synthetic"],
                "volume": 0,
            })
            return df, "synthetic_dxy"
        except Exception as exc2:
            raise DataQualityError(f"Both DXY sources failed. Yahoo: {yahoo_exc}; Synthetic: {exc2}") from exc2

    def get_snapshot(self) -> dict:
        """Get latest DXY snapshot from best available source."""
        try:
            snap = self._yahoo.get_snapshot()
            snap["provider"] = "yahoo_dxy"
            return snap
        except Exception as exc:
            logger.warning("CombinedDXY snapshot: Yahoo failed (%s)", exc)

        try:
            synth = self._synthetic.get_synthetic_dxy(bars=252, timeframe="1d")
            snap = _compute_snapshot(
                pd.DataFrame({
                    "close":  synth["dxy_synthetic"],
                    "open":   synth["dxy_synthetic"],
                    "high":   synth["dxy_synthetic"],
                    "low":    synth["dxy_synthetic"],
                    "volume": 0,
                }),
                source="synthetic_dxy",
            )
            snap["provider"] = "synthetic_dxy"
            return snap
        except Exception as exc2:
            return {"source": "none", "error": str(exc2)}


# ═══════════════════════════════════════════════════════════════════════════════
# Shared helper functions
# ═══════════════════════════════════════════════════════════════════════════════

def _apply_ice_formula(df: pd.DataFrame) -> pd.Series:
    """Apply the official ICE DXY formula to a DataFrame of FX rates."""
    result = _ICE_MULTIPLIER
    for pair, exp in _ICE_EXPONENTS.items():
        col = pair  # keep original case
        if col not in df.columns:
            # Try lowercase
            col = pair.lower()
        if col not in df.columns:
            raise DataQualityError(f"ICE formula: missing pair {pair}")
        result = result * (df[col] ** exp)
    return result


def _compute_snapshot(df: pd.DataFrame, source: str) -> dict:
    """Compute a price snapshot dict from a DXY OHLCV DataFrame."""
    if df.empty or "close" not in df.columns:
        return {"source": source, "error": "empty dataframe"}

    close = df["close"].dropna()
    if len(close) < 2:
        return {"source": source, "price": None, "error": "insufficient data"}

    price = float(close.iloc[-1])
    as_of = close.index[-1].isoformat() if hasattr(close.index[-1], "isoformat") else str(close.index[-1])

    # 1-day change
    chg_1d = None
    if len(close) >= 2:
        chg_1d = round((price / float(close.iloc[-2]) - 1) * 100, 3)

    # 1-week change (~5 trading days)
    chg_1w = None
    if len(close) >= 6:
        chg_1w = round((price / float(close.iloc[-6]) - 1) * 100, 3)

    # 1-month change (~21 trading days)
    chg_1m = None
    if len(close) >= 22:
        chg_1m = round((price / float(close.iloc[-22]) - 1) * 100, 3)

    # Moving averages
    sma20 = float(close.tail(20).mean()) if len(close) >= 20 else None
    sma50 = float(close.tail(50).mean()) if len(close) >= 50 else None
    sma200 = float(close.tail(200).mean()) if len(close) >= 200 else None

    # RSI-14
    rsi = _rsi(close, 14)

    # ATR (approximate from OHLC if available)
    atr_pct = None
    if all(c in df.columns for c in ("high", "low")):
        atr = _atr(df["high"].dropna(), df["low"].dropna(), close, 14)
        if atr is not None:
            atr_pct = round((atr / price) * 100, 3)

    # Staleness check
    last_ts = close.index[-1]
    if hasattr(last_ts, "tzinfo") and last_ts.tzinfo:
        age_h = (datetime.now(tz=timezone.utc) - last_ts).total_seconds() / 3600
    else:
        age_h = 0
    stale = age_h > _YAHOO_MAX_STALENESS_HOURS

    return {
        "price":          round(price, 3),
        "change_1d_pct":  chg_1d,
        "change_1w_pct":  chg_1w,
        "change_1m_pct":  chg_1m,
        "rsi_14":         round(rsi, 2) if rsi is not None else None,
        "sma20":          round(sma20, 3) if sma20 else None,
        "sma50":          round(sma50, 3) if sma50 else None,
        "sma200":         round(sma200, 3) if sma200 else None,
        "above_sma20":    bool(price > sma20) if sma20 else None,
        "above_sma50":    bool(price > sma50) if sma50 else None,
        "above_sma200":   bool(price > sma200) if sma200 else None,
        "atr_pct":        atr_pct,
        "source":         source,
        "as_of":          as_of,
        "stale":          stale,
    }


def _rsi(close: pd.Series, period: int = 14) -> Optional[float]:
    if len(close) < period + 1:
        return None
    delta = close.diff().dropna()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, float("nan"))
    rsi_series = 100 - (100 / (1 + rs))
    if rsi_series.empty or pd.isna(rsi_series.iloc[-1]):
        return None
    return float(rsi_series.iloc[-1])


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> Optional[float]:
    if len(close) < period + 1:
        return None
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr_val = tr.ewm(alpha=1 / period, adjust=False).mean().iloc[-1]
    return float(atr_val) if not math.isnan(atr_val) else None


def _validate_synthetic(df: pd.DataFrame) -> None:
    if df.empty:
        raise DataQualityError("SyntheticDXY: empty result")
    dxy = df["dxy_synthetic"].dropna()
    if len(dxy) < _MIN_BARS:
        raise DataQualityError(f"SyntheticDXY: only {len(dxy)} valid bars")
    # Sanity range: ICE DXY historically between 70 and 165
    if dxy.min() < 60 or dxy.max() > 180:
        logger.warning("SyntheticDXY: unusual range %.1f–%.1f (expected 70–165)", dxy.min(), dxy.max())
