"""Macro→Equity Stock Impact Engine — QTM v1.3.0.

Measures and estimates the impact of macroeconomic events on specific equities.
Correlations computed over: 20, 60, 120, 252 sessions.

IS_PAPER=True | EXECUTION_BLOCKED=True | READ_ONLY=True

Target tickers (portfolio + tech universe):
  NVDA, AMD, MU, AVGO, TSM, AAPL, MSFT, AMZN, GOOGL, META
  SPCX, CBRS, SMCI, USAR, INTC, MRVL, QBTS
  XLK, XLC, QQQ, SPY
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

IS_PAPER = True
EXECUTION_BLOCKED = True
READ_ONLY = True

CORR_WINDOWS = [20, 60, 120, 252]

# Portfolio and universe tickers
PORTFOLIO_TICKERS = ["NVDA", "AMD", "MU", "AVGO", "TSM",
                     "AAPL", "MSFT", "AMZN", "GOOGL", "META",
                     "SPCX", "CBRS", "SMCI", "USAR", "INTC", "MRVL", "QBTS"]

MACRO_FACTORS = {
    "CPI":          "Consumer Price Index (inflation)",
    "NFP":          "Non-Farm Payrolls (employment)",
    "FOMC":         "Fed Funds Rate decision",
    "YIELD_10Y":    "US 10-year Treasury yield",
    "YIELD_SPREAD": "10Y-2Y yield spread",
    "DXY":          "US Dollar Index",
    "WTI":          "WTI Crude Oil price",
    "VIX":          "CBOE Volatility Index",
}


@dataclass
class TickerMacroCorrelation:
    """Rolling correlations between a ticker's returns and macro factors."""
    ticker: str
    factor: str
    corr_20d:  Optional[float] = None
    corr_60d:  Optional[float] = None
    corr_120d: Optional[float] = None
    corr_252d: Optional[float] = None
    latest_return_1d: Optional[float] = None
    latest_return_5d: Optional[float] = None
    n_obs: int = 0
    computed_at: str = field(
        default_factory=lambda: datetime.now(tz=timezone.utc).isoformat()
    )

    def to_dict(self) -> dict:
        return self.__dict__

    def strongest_window(self) -> str:
        """Return the correlation window with the highest absolute correlation."""
        vals = {
            "20d":  self.corr_20d,
            "60d":  self.corr_60d,
            "120d": self.corr_120d,
            "252d": self.corr_252d,
        }
        valid = {k: abs(v) for k, v in vals.items() if v is not None}
        if not valid:
            return "N/A"
        return max(valid, key=valid.__getitem__)


@dataclass
class MacroImpactEstimate:
    """Estimated impact of a macro scenario on a specific ticker."""
    ticker: str
    scenario_name: str
    factor: str
    factor_move: float          # e.g. CPI surprise of +0.2pp
    estimated_return: float     # estimated equity return in pct
    confidence: str             # HIGH / MEDIUM / LOW
    based_on_window: str        # "60d corr" etc.
    historical_hit_rate: Optional[float] = None  # fraction of times this direction held
    warnings: list[str] = field(default_factory=list)
    computed_at: str = field(
        default_factory=lambda: datetime.now(tz=timezone.utc).isoformat()
    )

    def to_dict(self) -> dict:
        return self.__dict__


class StockImpactEngine:
    """Compute macro→equity correlations and impact estimates.

    Requires a price DataFrame indexed by date with ticker columns,
    and optional macro factor series (yield, DXY, etc.) from FRED/yfinance.
    """

    def __init__(self) -> None:
        self._price_cache: dict[str, pd.Series] = {}
        self._macro_cache: dict[str, pd.Series] = {}

    def set_prices(self, ticker: str, price_series: pd.Series) -> None:
        """Register daily close prices for a ticker."""
        s = price_series.copy()
        s.index = pd.to_datetime(s.index)
        self._price_cache[ticker.upper()] = s.sort_index()

    def set_macro_factor(self, factor: str, series: pd.Series) -> None:
        """Register a macro factor series (level, not return)."""
        s = series.copy()
        s.index = pd.to_datetime(s.index)
        self._macro_cache[factor.upper()] = s.sort_index()

    def _returns(self, series: pd.Series) -> pd.Series:
        return series.pct_change().dropna() * 100

    def compute_correlations(
        self,
        ticker: str,
        factor: str,
    ) -> TickerMacroCorrelation:
        """Compute rolling correlations between ticker returns and a macro factor.

        Returns a TickerMacroCorrelation with all 4 windows filled where data allows.
        """
        t = ticker.upper()
        f = factor.upper()

        result = TickerMacroCorrelation(ticker=t, factor=f)

        if t not in self._price_cache:
            logger.warning("StockImpactEngine: no price data for %s", t)
            return result
        if f not in self._macro_cache:
            logger.warning("StockImpactEngine: no macro data for %s", f)
            return result

        price_ret = self._returns(self._price_cache[t])
        macro_ret = self._returns(self._macro_cache[f])

        # Align on common dates
        common = price_ret.index.intersection(macro_ret.index)
        if len(common) < 20:
            logger.warning("StockImpactEngine: only %d common observations for %s/%s", len(common), t, f)
            return result

        p = price_ret.loc[common]
        m = macro_ret.loc[common]
        result.n_obs = len(common)

        # Latest returns
        result.latest_return_1d = round(float(p.iloc[-1]), 3) if len(p) >= 1 else None
        result.latest_return_5d = round(float(p.iloc[-5:].mean()), 3) if len(p) >= 5 else None

        for window, attr in zip(CORR_WINDOWS, ["corr_20d", "corr_60d", "corr_120d", "corr_252d"]):
            if len(common) >= window:
                p_w = p.iloc[-window:]
                m_w = m.iloc[-window:]
                try:
                    r = float(p_w.corr(m_w))
                    if np.isfinite(r):
                        setattr(result, attr, round(r, 4))
                except Exception as exc:
                    logger.warning("corr %s/%s/%dd failed: %s", t, f, window, exc)

        return result

    def compute_all_correlations(
        self,
        tickers: Optional[list[str]] = None,
        factors: Optional[list[str]] = None,
    ) -> list[TickerMacroCorrelation]:
        """Compute correlations for all ticker × factor combinations."""
        tickers = [t.upper() for t in (tickers or list(self._price_cache.keys()))]
        factors = [f.upper() for f in (factors or list(self._macro_cache.keys()))]
        results = []
        for ticker in tickers:
            for factor in factors:
                results.append(self.compute_correlations(ticker, factor))
        return results

    def estimate_impact(
        self,
        ticker: str,
        factor: str,
        factor_move: float,
        scenario_name: str = "custom",
        preferred_window: str = "60d",
    ) -> MacroImpactEstimate:
        """Estimate equity return given a macro factor move.

        Uses the correlation and historical standard deviation:
        estimated_return = correlation × (factor_move / factor_std) × equity_std

        Parameters
        ----------
        ticker : str
        factor : str
        factor_move : float
            Move in the factor (e.g. +0.2 for a +0.2pp CPI surprise).
        scenario_name : str
        preferred_window : str
            Correlation window to use: "20d", "60d", "120d", "252d".
        """
        t = ticker.upper()
        f = factor.upper()
        warnings: list[str] = []

        corr_obj = self.compute_correlations(t, f)
        corr_val = getattr(corr_obj, f"corr_{preferred_window}", None)
        if corr_val is None:
            # Fall back to longest available window
            for w in ["252d", "120d", "60d", "20d"]:
                corr_val = getattr(corr_obj, f"corr_{w}", None)
                if corr_val is not None:
                    preferred_window = w
                    warnings.append(f"Fell back to {w} correlation")
                    break

        if corr_val is None:
            warnings.append("No correlation available — returning 0")
            return MacroImpactEstimate(
                ticker=t, scenario_name=scenario_name, factor=f,
                factor_move=factor_move, estimated_return=0.0,
                confidence="LOW", based_on_window="N/A",
                warnings=warnings,
            )

        # Compute standard deviations
        equity_std = factor_std = None
        if t in self._price_cache:
            equity_std = float(self._returns(self._price_cache[t]).iloc[-252:].std())
        if f in self._macro_cache:
            factor_std = float(self._returns(self._macro_cache[f]).iloc[-252:].std())

        if equity_std is None or factor_std is None or factor_std == 0:
            # Simple linear approximation
            est_return = corr_val * factor_move * 2.0  # rough scaling
            warnings.append("Std dev not available — using simplified impact estimate")
        else:
            factor_move_std = factor_move / factor_std
            est_return = corr_val * factor_move_std * equity_std

        # Confidence based on correlation magnitude
        abs_corr = abs(corr_val)
        if abs_corr >= 0.5:
            confidence = "HIGH"
        elif abs_corr >= 0.3:
            confidence = "MEDIUM"
        else:
            confidence = "LOW"
            warnings.append(f"Low correlation ({corr_val:.2f}) — estimate unreliable")

        return MacroImpactEstimate(
            ticker=t,
            scenario_name=scenario_name,
            factor=f,
            factor_move=factor_move,
            estimated_return=round(est_return, 3),
            confidence=confidence,
            based_on_window=preferred_window,
            warnings=warnings,
        )

    def top_sensitive_tickers(
        self,
        factor: str,
        n: int = 5,
        window: str = "60d",
    ) -> list[tuple[str, float]]:
        """Return the N tickers most correlated (by absolute value) with a factor."""
        f = factor.upper()
        results = []
        for ticker in self._price_cache:
            corr_obj = self.compute_correlations(ticker, f)
            val = getattr(corr_obj, f"corr_{window}", None)
            if val is not None and np.isfinite(val):
                results.append((ticker, val))
        results.sort(key=lambda x: abs(x[1]), reverse=True)
        return results[:n]

    def load_prices_from_yfinance(
        self,
        tickers: Optional[list[str]] = None,
        period: str = "2y",
    ) -> None:
        """Convenience: load multiple ticker prices from yfinance."""
        try:
            import yfinance as yf
        except ImportError:
            logger.error("yfinance not installed")
            return

        tickers = tickers or PORTFOLIO_TICKERS
        for ticker in tickers:
            try:
                df = yf.download(ticker, period=period, progress=False, auto_adjust=True)
                if not df.empty:
                    close = df["Close"].squeeze().dropna()
                    self.set_prices(ticker, close)
                    logger.info("Loaded %d bars for %s", len(close), ticker)
            except Exception as exc:
                logger.warning("Failed to load %s: %s", ticker, exc)

    def load_macro_from_fred(self, fred_client) -> None:
        """Load macro factor series from FRED client."""
        series_map = {
            "YIELD_10Y":    "GS10",
            "YIELD_SPREAD": "T10Y2Y",
        }
        for factor, fred_id in series_map.items():
            try:
                s = fred_client.get_series(fred_id, "2020-01-01")
                if not s.empty:
                    self.set_macro_factor(factor, s)
            except Exception as exc:
                logger.warning("Failed to load %s from FRED: %s", factor, exc)

    def load_macro_from_yfinance(self) -> None:
        """Load DXY and VIX from yfinance."""
        try:
            import yfinance as yf
        except ImportError:
            logger.error("yfinance not installed")
            return

        yf_map = {"DXY": "DX-Y.NYB", "VIX": "^VIX", "WTI": "CL=F"}
        for factor, ticker in yf_map.items():
            try:
                df = yf.download(ticker, period="2y", progress=False, auto_adjust=True)
                if not df.empty:
                    close = df["Close"].squeeze().dropna()
                    self.set_macro_factor(factor, close)
            except Exception as exc:
                logger.warning("Failed to load %s (%s): %s", factor, ticker, exc)
