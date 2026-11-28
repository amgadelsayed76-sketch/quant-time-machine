"""DXY↔Equity correlation analysis — QTM v1.2.0.

Computes Pearson, Spearman, Rolling, Beta, Lagged correlations between
the ICE DXY index and a list of US equities.

Target stocks: NVDA AMD MU AVGO TSM MSFT AAPL AMZN GOOGL META TSLA PLTR SOFI

IS_PAPER=True | EXECUTION_BLOCKED=True | READ_ONLY=True
"""
from __future__ import annotations

import logging
import math
from datetime import date, timedelta
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf
from scipy import stats

from .dxy_provider import DXYProvider, DataQualityError

logger = logging.getLogger(__name__)

IS_PAPER = True
EXECUTION_BLOCKED = True
READ_ONLY = True

# ── Default analysis universe ───────────────────────────────────────────────────
DEFAULT_TICKERS = [
    "NVDA", "AMD", "MU", "AVGO", "TSM",
    "MSFT", "AAPL", "AMZN", "GOOGL", "META",
    "TSLA", "PLTR", "SOFI",
]

# ── Lookback windows (trading days) ────────────────────────────────────────────
WINDOWS = [20, 60, 120, 252]

# ── Lag range for lagged-correlation analysis ───────────────────────────────────
LAG_DAYS = [-5, -3, -2, -1, 0, 1, 2, 3, 5]

SECTOR_MAP: dict[str, str] = {
    "NVDA": "Semiconductors", "AMD": "Semiconductors",
    "MU":   "Semiconductors", "AVGO": "Semiconductors",
    "TSM":  "Semiconductors",
    "MSFT": "Software",       "AAPL": "Consumer Tech",
    "AMZN": "E-commerce/Cloud", "GOOGL": "Internet",
    "META": "Social Media",   "TSLA": "EV/Automotive",
    "PLTR": "Software",       "SOFI": "Fintech",
}


# ═══════════════════════════════════════════════════════════════════════════════
# DXYImpactAnalyzer
# ═══════════════════════════════════════════════════════════════════════════════

class DXYImpactAnalyzer:
    """
    Computes how DXY movements affect individual US equities.

    Usage
    -----
    analyzer = DXYImpactAnalyzer()
    results = analyzer.run(tickers=DEFAULT_TICKERS)
    # results[ticker] → DXYExposureResult
    """

    def __init__(self, dxy_provider: Optional[DXYProvider] = None) -> None:
        self._dxy = dxy_provider or DXYProvider()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        tickers: Optional[list[str]] = None,
        windows: Optional[list[int]] = None,
        lags: Optional[list[int]] = None,
        period: str = "5y",
    ) -> dict[str, "DXYExposureResult"]:
        """
        Run full DXY impact analysis for all tickers.

        Returns
        -------
        dict[str, DXYExposureResult]
        """
        tickers = tickers or DEFAULT_TICKERS
        windows = windows or WINDOWS
        lags = lags or LAG_DAYS

        # 1. Fetch DXY daily closes
        try:
            dxy_df = self._dxy.get_history(period=period, interval="1d")
            dxy_close = dxy_df["close"].copy()
            dxy_close.index = dxy_close.index.normalize()
        except DataQualityError as exc:
            logger.error("DXYImpactAnalyzer: cannot fetch DXY data: %s", exc)
            return {}

        # 2. Fetch equity data
        equity_data = self._fetch_equities(tickers, period)

        # 3. Compute per-ticker analysis
        results: dict[str, DXYExposureResult] = {}
        for ticker in tickers:
            if ticker not in equity_data or equity_data[ticker].empty:
                logger.warning("DXYImpactAnalyzer: no data for %s", ticker)
                continue
            try:
                result = self._analyse_ticker(
                    ticker=ticker,
                    equity_close=equity_data[ticker],
                    dxy_close=dxy_close,
                    windows=windows,
                    lags=lags,
                )
                results[ticker] = result
            except Exception as exc:
                logger.warning("DXYImpactAnalyzer: failed for %s: %s", ticker, exc)

        return results

    def get_correlation_matrix(
        self,
        tickers: Optional[list[str]] = None,
        window: int = 60,
        period: str = "2y",
    ) -> pd.DataFrame:
        """
        Return a correlation matrix: DXY + all tickers for a given window.

        Returns
        -------
        pd.DataFrame
            Square matrix of Pearson correlations (daily returns).
        """
        tickers = tickers or DEFAULT_TICKERS
        all_tickers = ["DXY"] + tickers

        try:
            dxy_df = self._dxy.get_history(period=period, interval="1d")
            dxy_close = dxy_df["close"].rename("DXY")
            dxy_close.index = dxy_close.index.normalize()
        except DataQualityError as exc:
            logger.error("get_correlation_matrix: DXY fetch failed: %s", exc)
            return pd.DataFrame()

        equity_data = self._fetch_equities(tickers, period)
        combined = {"DXY": dxy_close}
        for t, s in equity_data.items():
            if not s.empty:
                combined[t] = s

        df = pd.DataFrame(combined).dropna()
        if df.empty or len(df) < window:
            return pd.DataFrame()

        returns = df.tail(window).pct_change().dropna()
        return returns.corr(method="pearson").round(4)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _fetch_equities(tickers: list[str], period: str) -> dict[str, pd.Series]:
        """Batch-fetch daily closes for all equities."""
        try:
            raw = yf.download(
                tickers,
                period=period,
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=True,
            )
            if raw.empty:
                return {}

            if isinstance(raw.columns, pd.MultiIndex):
                closes = raw["Close"]
            else:
                closes = raw[["Close"]].rename(columns={"Close": tickers[0]}) if len(tickers) == 1 else raw

            result = {}
            for t in tickers:
                if t in closes.columns:
                    s = closes[t].dropna()
                    s.index = pd.to_datetime(s.index, utc=True).normalize()
                    result[t] = s
            return result
        except Exception as exc:
            logger.error("_fetch_equities failed: %s", exc)
            return {}

    def _analyse_ticker(
        self,
        ticker: str,
        equity_close: pd.Series,
        dxy_close: pd.Series,
        windows: list[int],
        lags: list[int],
    ) -> "DXYExposureResult":
        """Full DXY impact analysis for one equity."""
        # Align DXY and equity on common dates
        merged = pd.DataFrame({"dxy": dxy_close, "equity": equity_close}).dropna()
        n_bars = len(merged)

        warnings: list[str] = []
        if n_bars < 60:
            warnings.append(f"Only {n_bars} aligned bars — results may be unreliable")

        # Daily log-returns
        dxy_ret = np.log(merged["dxy"] / merged["dxy"].shift(1)).dropna()
        eq_ret = np.log(merged["equity"] / merged["equity"].shift(1)).dropna()
        # Align after differencing
        both = pd.DataFrame({"dxy": dxy_ret, "eq": eq_ret}).dropna()

        # --- Static correlations per window ---
        correlation_rows: list[dict] = []
        for w in windows:
            if len(both) < w:
                continue
            sub = both.tail(w)
            pearson, p_pearson = _safe_pearsonr(sub["dxy"], sub["eq"])
            spearman, _ = _safe_spearmanr(sub["dxy"], sub["eq"])
            beta, r2 = _linear_beta(sub["dxy"], sub["eq"])
            correlation_rows.append({
                "window": w,
                "pearson": pearson,
                "spearman": spearman,
                "beta_to_dxy": beta,
                "r_squared": r2,
                "p_value": p_pearson,
                "significant": (p_pearson < 0.05) if p_pearson is not None else None,
                "n_obs": len(sub),
            })

        # --- Rolling correlation (20-day) ---
        rolling_corr: Optional[dict] = None
        if len(both) >= 40:
            roll = both["eq"].rolling(20).corr(both["dxy"]).dropna()
            rolling_corr = {
                "window": 20,
                "dates": [d.isoformat() for d in roll.index],
                "values": [round(v, 4) if not math.isnan(v) else None for v in roll.values],
            }

        # --- Lagged correlation ---
        lagged_rows: list[Optional[float]] = []
        for lag in lags:
            dxy_shifted = both["dxy"].shift(lag)
            combined_lag = pd.DataFrame({"dxy_lag": dxy_shifted, "eq": both["eq"]}).dropna()
            if len(combined_lag) < 20:
                lagged_rows.append(None)
                continue
            corr, _ = _safe_pearsonr(combined_lag["dxy_lag"], combined_lag["eq"])
            lagged_rows.append(round(corr, 4) if corr is not None else None)

        best_lag_idx = None
        best_lag_val = None
        valid_lags = [(i, v) for i, v in enumerate(lagged_rows) if v is not None]
        if valid_lags:
            best_lag_idx, best_lag_val = max(valid_lags, key=lambda x: abs(x[1]))

        lagged_analysis = {
            "lags": lags,
            "pearson_by_lag": lagged_rows,
            "best_lag": lags[best_lag_idx] if best_lag_idx is not None else None,
            "best_pearson": best_lag_val,
        }

        # --- Scenario impact ---
        # Use 60-day beta if available, else 120-day
        scenario_beta = None
        for row in correlation_rows:
            if row["window"] == 60 and row["beta_to_dxy"] is not None:
                scenario_beta = row["beta_to_dxy"]
                break
        if scenario_beta is None:
            for row in correlation_rows:
                if row["beta_to_dxy"] is not None:
                    scenario_beta = row["beta_to_dxy"]
                    break

        scenarios = {}
        for move in [-0.03, -0.02, -0.01, 0.01, 0.02, 0.03]:
            key = f"dxy_{'up' if move > 0 else 'down'}_{int(abs(move)*100)}pct"
            if scenario_beta is not None:
                impact = round(scenario_beta * move * 100, 2)
                scenarios[key] = impact
            else:
                scenarios[key] = None

        # --- Exposure label ---
        primary_pearson = None
        for row in correlation_rows:
            if row["window"] == 60 and row["pearson"] is not None:
                primary_pearson = row["pearson"]
                break
        if primary_pearson is None and correlation_rows:
            primary_pearson = correlation_rows[-1].get("pearson")

        exposure_label, exposure_score = _classify_exposure(primary_pearson, n_bars)

        return DXYExposureResult(
            ticker=ticker,
            sector=SECTOR_MAP.get(ticker),
            exposure_label=exposure_label,
            exposure_score=exposure_score,
            correlation_rows=correlation_rows,
            rolling_corr=rolling_corr,
            lagged_analysis=lagged_analysis,
            scenario_impact=scenarios,
            data_start=merged.index[0].isoformat() if len(merged) > 0 else None,
            data_end=merged.index[-1].isoformat() if len(merged) > 0 else None,
            n_bars=n_bars,
            warnings=warnings,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# DXYExposureResult
# ═══════════════════════════════════════════════════════════════════════════════

class DXYExposureResult:
    """Holds the full DXY impact analysis for one equity."""

    def __init__(
        self,
        ticker: str,
        sector: Optional[str],
        exposure_label: str,
        exposure_score: float,
        correlation_rows: list[dict],
        rolling_corr: Optional[dict],
        lagged_analysis: dict,
        scenario_impact: dict,
        data_start: Optional[str],
        data_end: Optional[str],
        n_bars: int,
        warnings: list[str],
    ) -> None:
        self.ticker = ticker
        self.sector = sector
        self.exposure_label = exposure_label    # Positive / Negative / Neutral / Insufficient Data
        self.exposure_score = exposure_score    # -1 .. +1
        self.correlation_rows = correlation_rows
        self.rolling_corr = rolling_corr
        self.lagged_analysis = lagged_analysis
        self.scenario_impact = scenario_impact
        self.data_start = data_start
        self.data_end = data_end
        self.n_bars = n_bars
        self.warnings = warnings

    def get_window_corr(self, window: int) -> Optional[dict]:
        for row in self.correlation_rows:
            if row["window"] == window:
                return row
        return None

    def summary(self) -> str:
        corr60 = self.get_window_corr(60)
        p = corr60["pearson"] if corr60 else None
        return (
            f"{self.ticker}: {self.exposure_label} (score={self.exposure_score:+.2f}, "
            f"r60={p:.3f if p is not None else 'N/A'}, n={self.n_bars})"
        )

    def to_dict(self) -> dict:
        return {
            "ticker": self.ticker,
            "sector": self.sector,
            "exposure_label": self.exposure_label,
            "exposure_score": self.exposure_score,
            "correlation_rows": self.correlation_rows,
            "rolling_corr": self.rolling_corr,
            "lagged_analysis": self.lagged_analysis,
            "scenario_impact": self.scenario_impact,
            "data_start": self.data_start,
            "data_end": self.data_end,
            "n_bars": self.n_bars,
            "warnings": self.warnings,
        }


# ═══════════════════════════════════════════════════════════════════════════════
# Statistical helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _safe_pearsonr(x: pd.Series, y: pd.Series) -> tuple[Optional[float], Optional[float]]:
    try:
        r, p = stats.pearsonr(x.values, y.values)
        return (round(float(r), 4), round(float(p), 4))
    except Exception:
        return None, None


def _safe_spearmanr(x: pd.Series, y: pd.Series) -> tuple[Optional[float], Optional[float]]:
    try:
        r, p = stats.spearmanr(x.values, y.values)
        return (round(float(r), 4), round(float(p), 4))
    except Exception:
        return None, None


def _linear_beta(x: pd.Series, y: pd.Series) -> tuple[Optional[float], Optional[float]]:
    """OLS beta of y on x. Returns (beta, R²)."""
    try:
        slope, intercept, r, p, se = stats.linregress(x.values, y.values)
        return round(float(slope), 4), round(float(r ** 2), 4)
    except Exception:
        return None, None


def _classify_exposure(
    pearson: Optional[float],
    n_bars: int,
) -> tuple[str, float]:
    """
    Returns (label, score) where score ∈ [-1, +1].

    Positive label  → DXY up means equity up (USD-positive)
    Negative label  → DXY up means equity down (USD-negative)
    """
    if n_bars < 30 or pearson is None:
        return "Insufficient Data", 0.0

    score = max(-1.0, min(1.0, pearson))

    if score > 0.3:
        label = "Positive"       # equity benefits from stronger USD
    elif score < -0.3:
        label = "Negative"       # equity hurt by stronger USD (typical for tech multinationals)
    elif -0.1 <= score <= 0.1:
        label = "Neutral"
    else:
        label = "Weak Positive" if score > 0 else "Weak Negative"

    return label, round(score, 4)
