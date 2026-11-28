"""Oil & Gas price data provider — WTI, Brent, Natural Gas.

Primary source: yfinance (CL=F, BZ=F, NG=F) — no key required.
Secondary: EIA API for inventory data — free key: eia.gov/opendata/

IS_PAPER=True | EXECUTION_BLOCKED=True | READ_ONLY=True

Symbols:
  CL=F  — WTI Crude Oil Futures (front month)
  BZ=F  — Brent Crude Oil Futures
  NG=F  — Natural Gas Futures (Henry Hub)
  RB=F  — RBOB Gasoline Futures
  HO=F  — Heating Oil Futures
  XLE   — Energy Select Sector SPDR ETF
  XOP   — Oil & Gas Exploration ETF
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

IS_PAPER = True
EXECUTION_BLOCKED = True
READ_ONLY = True

# yfinance tickers for oil & gas
OIL_TICKERS = {
    "WTI":          "CL=F",
    "BRENT":        "BZ=F",
    "NATURAL_GAS":  "NG=F",
    "GASOLINE":     "RB=F",
    "HEATING_OIL":  "HO=F",
    "XLE":          "XLE",
    "XOP":          "XOP",
}

# EIA series IDs (requires EIA API key)
EIA_SERIES = {
    "US_CRUDE_INVENTORIES":  "PET.WCRSTUS1.W",
    "US_CRUDE_PRODUCTION":   "PET.WCRFPUS2.W",
    "OPEC_PRODUCTION":       "PET.PAPRPG02.M",
}


@dataclass
class OilSnapshot:
    """Current oil & gas market snapshot."""
    wti_price:       Optional[float] = None
    brent_price:     Optional[float] = None
    nat_gas_price:   Optional[float] = None
    wti_change_1d:   Optional[float] = None
    brent_change_1d: Optional[float] = None
    ng_change_1d:    Optional[float] = None
    wti_change_1w:   Optional[float] = None
    brent_change_1w: Optional[float] = None
    spread_wb:       Optional[float] = None   # Brent - WTI spread
    xle_price:       Optional[float] = None
    xle_change_1d:   Optional[float] = None
    source:   str = "yfinance"
    warnings: list[str] = field(default_factory=list)
    fetched_at: str = field(
        default_factory=lambda: datetime.now(tz=timezone.utc).isoformat()
    )

    def __post_init__(self) -> None:
        if self.wti_price and self.brent_price:
            self.spread_wb = round(self.brent_price - self.wti_price, 2)

    def regime_label(self) -> str:
        """Simple oil price regime based on WTI level."""
        if self.wti_price is None:
            return "UNKNOWN"
        if self.wti_price >= 90:
            return "HIGH_OIL"
        if self.wti_price >= 70:
            return "MODERATE_OIL"
        if self.wti_price >= 50:
            return "LOW_OIL"
        return "VERY_LOW_OIL"

    def to_dict(self) -> dict:
        return self.__dict__


class OilProvider:
    """Oil & Gas price provider using yfinance as primary source."""

    def __init__(self) -> None:
        try:
            import yfinance as yf
            self._yf = yf
        except ImportError:
            logger.error("yfinance not installed — pip install yfinance")
            self._yf = None

    def _fetch(self, ticker: str, period: str = "5d") -> Optional[pd.DataFrame]:
        if self._yf is None:
            return None
        try:
            df = self._yf.download(ticker, period=period, progress=False, auto_adjust=True)
            if df.empty:
                logger.warning("OilProvider: no data for %s", ticker)
                return None
            return df
        except Exception as exc:
            logger.warning("OilProvider: failed to fetch %s: %s", ticker, exc)
            return None

    def get_history(
        self,
        name: str,
        period: str = "1y",
    ) -> pd.Series:
        """Return daily Close price series for a named oil product."""
        ticker = OIL_TICKERS.get(name.upper())
        if not ticker:
            raise KeyError(f"Unknown oil series: '{name}'. Known: {sorted(OIL_TICKERS)}")
        df = self._fetch(ticker, period)
        if df is None:
            return pd.Series(name=name, dtype=float)
        close = df["Close"].squeeze()
        close.name = name
        return close.dropna()

    def get_snapshot(self) -> OilSnapshot:
        """Return current oil & gas market snapshot."""
        snap = OilSnapshot()
        warnings: list[str] = []

        for name, attr_price, attr_1d, attr_1w in [
            ("WTI",         "wti_price",     "wti_change_1d",   "wti_change_1w"),
            ("BRENT",       "brent_price",   "brent_change_1d", "brent_change_1w"),
            ("NATURAL_GAS", "nat_gas_price", "ng_change_1d",    None),
            ("XLE",         "xle_price",     "xle_change_1d",   None),
        ]:
            df = self._fetch(OIL_TICKERS[name], "10d")
            if df is None:
                warnings.append(f"{name}: data unavailable")
                continue
            closes = df["Close"].squeeze().dropna()
            if len(closes) < 2:
                warnings.append(f"{name}: insufficient data")
                continue
            price = float(closes.iloc[-1])
            prev_d = float(closes.iloc[-2])
            setattr(snap, attr_price, round(price, 3))
            setattr(snap, attr_1d, round((price - prev_d) / prev_d * 100, 2) if prev_d else None)
            if attr_1w and len(closes) >= 6:
                prev_w = float(closes.iloc[-6])
                setattr(snap, attr_1w, round((price - prev_w) / prev_w * 100, 2) if prev_w else None)
            time.sleep(0.3)

        snap.warnings = warnings
        return snap

    def get_multi_history(
        self,
        names: Optional[list[str]] = None,
        period: str = "1y",
    ) -> pd.DataFrame:
        """Return DataFrame with Close prices for multiple oil products."""
        if names is None:
            names = ["WTI", "BRENT", "NATURAL_GAS"]
        frames: dict[str, pd.Series] = {}
        for name in names:
            s = self.get_history(name, period)
            if not s.empty:
                frames[name] = s
        if not frames:
            return pd.DataFrame()
        return pd.DataFrame(frames)
