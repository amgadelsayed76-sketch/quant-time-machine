"""Currency Strength Index (CSI) for 8 major currencies — QTM v1.2.0.

Computes a 0–100 relative strength score for: USD, EUR, GBP, JPY, CAD, AUD, NZD, CHF.
Data source: Yahoo Finance FX pairs (always uses closing prices).

IS_PAPER=True | EXECUTION_BLOCKED=True | READ_ONLY=True
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

import pandas as pd
from quant.data.providers import YFinanceProvider

logger = logging.getLogger(__name__)

IS_PAPER = True
EXECUTION_BLOCKED = True
READ_ONLY = True

# ── The 8 major currencies ──────────────────────────────────────────────────────
MAJORS = ["USD", "EUR", "GBP", "JPY", "CAD", "AUD", "NZD", "CHF"]

# ── Yahoo FX pair tickers for each currency's strength computation ──────────────
# For each currency we need pairs that contain it.
# Convention: we always read in "USD base" form and invert when needed.
# Pairs below are (yahoo_ticker, base, quote) — base ÷ quote expressed in that pair.
_PAIRS: list[tuple[str, str, str]] = [
    ("EURUSD=X", "EUR", "USD"),
    ("GBPUSD=X", "GBP", "USD"),
    ("USDJPY=X", "USD", "JPY"),
    ("USDCAD=X", "USD", "CAD"),
    ("AUDUSD=X", "AUD", "USD"),
    ("NZDUSD=X", "NZD", "USD"),
    ("USDCHF=X", "USD", "CHF"),
    ("EURGBP=X", "EUR", "GBP"),
    ("EURJPY=X", "EUR", "JPY"),
    ("GBPJPY=X", "GBP", "JPY"),
    ("CADJPY=X", "CAD", "JPY"),
    ("AUDJPY=X", "AUD", "JPY"),
    ("NZDJPY=X", "NZD", "JPY"),
    ("EURCHF=X", "EUR", "CHF"),
    ("GBPCHF=X", "GBP", "CHF"),
    ("AUDCAD=X", "AUD", "CAD"),
    ("AUDNZD=X", "AUD", "NZD"),
    ("CADCHF=X", "CAD", "CHF"),
    ("NZDCAD=X", "NZD", "CAD"),
    ("NZDCHF=X", "NZD", "CHF"),
    ("EURCAD=X", "EUR", "CAD"),
    ("EURAUD=X", "EUR", "AUD"),
    ("EURNZD=X", "EUR", "NZD"),
    ("GBPCAD=X", "GBP", "CAD"),
    ("GBPAUD=X", "GBP", "AUD"),
    ("GBPNZD=X", "GBP", "NZD"),
    ("AUDCHF=X", "AUD", "CHF"),
    ("NZDCHF=X", "NZD", "CHF"),
]
# Remove duplicates
_PAIRS = list({t: (t, b, q) for t, b, q in _PAIRS}.values())

# Period for CSI calculation
_CSI_PERIOD = 20   # bars for the momentum window


class CurrencyStrengthProvider:
    """
    Computes a relative Currency Strength Index (CSI) for 8 major currencies.

    Method (Chande Momentum Oscillator cross-pair approach):
    1. Fetch closing prices for all 28 FX pairs.
    2. Compute the percentage change over the lookback period for each pair.
    3. For each currency: sum the signed % changes of all pairs it appears in
       (positive when it is the base, negative when it is the quote).
    4. Normalise the cumulative score to a 0–100 scale across the 8 currencies.

    Usage
    -----
    csp = CurrencyStrengthProvider()
    result = csp.get_strength()
    # result.scores  → {'USD': 72.1, 'EUR': 44.3, ...}
    # result.ranked  → ['USD', 'JPY', ...]
    # result.usd_rank → 1
    """

    def __init__(self, period: int = _CSI_PERIOD) -> None:
        self._period = period
        self._cached_df: Optional[pd.DataFrame] = None
        self._cached_at: Optional[datetime] = None
        self._cache_ttl_minutes = 60

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_strength(self, lookback_bars: int = 20) -> "CSIResult":
        """
        Compute the currency strength for the 8 majors.

        Parameters
        ----------
        lookback_bars : int
            Number of recent bars to measure momentum over.

        Returns
        -------
        CSIResult
        """
        df = self._get_pair_closes()
        if df.empty or len(df) < lookback_bars + 1:
            raise RuntimeError(f"Not enough FX pair data: {len(df)} bars (need {lookback_bars + 1})")

        scores = self._compute_csi(df, lookback_bars)
        normalised = self._normalise_to_100(scores)

        ranked = sorted(normalised, key=lambda c: normalised[c], reverse=True)
        usd_rank = ranked.index("USD") + 1 if "USD" in ranked else -1
        as_of = df.index[-1].isoformat() if hasattr(df.index[-1], "isoformat") else str(df.index[-1])

        return CSIResult(
            scores=normalised,
            raw_scores=scores,
            ranked=ranked,
            usd_rank=usd_rank,
            methodology=f"cross-pair momentum (lookback={lookback_bars} bars)",
            as_of=as_of,
            n_pairs=len([c for c in df.columns]),
            n_bars=len(df),
        )

    def get_time_series(self, lookback_bars: int = 20, periods: int = 60) -> pd.DataFrame:
        """
        Return a DataFrame of CSI scores over the last ``periods`` days.

        Returns
        -------
        pd.DataFrame
            Index: DatetimeIndex, Columns: USD, EUR, GBP, JPY, CAD, AUD, NZD, CHF
        """
        df = self._get_pair_closes()
        if df.empty:
            return pd.DataFrame(columns=MAJORS)

        rows = []
        # Walk backwards to compute CSI at each historical date
        total = min(periods, len(df) - lookback_bars - 1)
        for i in range(total, 0, -1):
            window = df.iloc[-(i + lookback_bars + 1):-(i)]
            if len(window) < lookback_bars + 1:
                continue
            scores = self._compute_csi(window, lookback_bars)
            normalised = self._normalise_to_100(scores)
            rows.append({"datetime": window.index[-1], **normalised})

        if not rows:
            return pd.DataFrame(columns=MAJORS)

        result = pd.DataFrame(rows).set_index("datetime")
        return result[MAJORS].fillna(50.0)   # 50 = neutral if data missing

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_pair_closes(self) -> pd.DataFrame:
        """Fetch and cache closing prices for all FX pairs."""
        now = datetime.now(tz=timezone.utc)
        if (
            self._cached_df is not None
            and self._cached_at is not None
            and (now - self._cached_at).total_seconds() < self._cache_ttl_minutes * 60
        ):
            return self._cached_df

        tickers = [t for t, _, _ in _PAIRS]
        logger.info("CurrencyStrength: downloading %d FX pairs via YFinanceProvider", len(tickers))

        provider = YFinanceProvider()
        pair_series: dict[str, pd.Series] = {}
        for ticker in tickers:
            try:
                df = provider.fetch_ohlcv(symbol=ticker, interval="1d", period="3mo")
                if not df.empty and "close" in df.columns:
                    col_name = ticker.replace("=X", "")
                    pair_series[col_name] = df["close"].dropna()
            except Exception as exc:
                logger.debug("CurrencyStrength: skipping %s: %s", ticker, exc)

        if not pair_series:
            logger.warning("CurrencyStrength: no FX pair data fetched")
            return pd.DataFrame()

        closes = pd.DataFrame(pair_series).dropna(how="all")
        self._cached_df = closes
        self._cached_at = now
        logger.info("CurrencyStrength: %d bars × %d pairs loaded", len(closes), len(closes.columns))
        return closes

    def _compute_csi(self, df: pd.DataFrame, lookback: int) -> dict[str, float]:
        """
        Compute raw CSI score for each currency.

        For pair (base/quote): pct_change = (close_now / close_N_ago) - 1
        base  currency accumulates +pct_change
        quote currency accumulates -pct_change
        """
        if len(df) < lookback + 1:
            return {c: 0.0 for c in MAJORS}

        current = df.iloc[-1]
        past = df.iloc[-(lookback + 1)]

        scores = {c: 0.0 for c in MAJORS}
        pair_count = {c: 0 for c in MAJORS}

        for ticker, base, quote in _PAIRS:
            col = ticker.replace("=X", "")
            if col not in df.columns:
                continue
            curr_val = current.get(col)
            past_val = past.get(col)
            if pd.isna(curr_val) or pd.isna(past_val) or past_val == 0:
                continue

            pct = (curr_val / past_val) - 1.0

            if base in scores:
                scores[base] += pct
                pair_count[base] += 1
            if quote in scores:
                scores[quote] -= pct
                pair_count[quote] += 1

        # Normalise by pair count to avoid bias from currencies with more pairs
        for c in MAJORS:
            if pair_count[c] > 0:
                scores[c] = scores[c] / pair_count[c]

        return scores

    @staticmethod
    def _normalise_to_100(scores: dict[str, float]) -> dict[str, float]:
        """Map raw scores to 0–100 range."""
        if not scores:
            return {c: 50.0 for c in MAJORS}

        vals = list(scores.values())
        min_v, max_v = min(vals), max(vals)
        if max_v == min_v:
            return {c: 50.0 for c in MAJORS}

        return {
            c: round(((v - min_v) / (max_v - min_v)) * 100, 2)
            for c, v in scores.items()
        }


# ── Result dataclass ────────────────────────────────────────────────────────────

class CSIResult:
    """Holds the output of a CurrencyStrengthProvider.get_strength() call."""

    def __init__(
        self,
        scores: dict[str, float],
        raw_scores: dict[str, float],
        ranked: list[str],
        usd_rank: int,
        methodology: str,
        as_of: str,
        n_pairs: int,
        n_bars: int,
    ) -> None:
        self.scores = scores          # 0–100 normalised
        self.raw_scores = raw_scores  # raw cross-pair momentum
        self.ranked = ranked          # strongest first
        self.usd_rank = usd_rank
        self.methodology = methodology
        self.as_of = as_of
        self.n_pairs = n_pairs
        self.n_bars = n_bars

    def to_dict(self) -> dict:
        return {
            "scores":      self.scores,
            "ranked":      self.ranked,
            "usd_rank":    self.usd_rank,
            "methodology": self.methodology,
            "as_of":       self.as_of,
            "n_pairs":     self.n_pairs,
            "n_bars":      self.n_bars,
        }

    def __repr__(self) -> str:
        ranking = " > ".join(self.ranked[:4]) + " > ..."
        return (
            f"CSIResult(USD={self.scores.get('USD', 0):.1f}/100, "
            f"rank={self.usd_rank}, "
            f"top: {ranking}, as_of={self.as_of})"
        )

    def usd_label(self) -> str:
        """Human-readable USD strength label (0–100 scale)."""
        score = self.scores.get("USD", 50.0)
        if score >= 75:
            return "STRONG"
        if score >= 60:
            return "MODERATELY_STRONG"
        if score >= 40:
            return "NEUTRAL"
        if score >= 25:
            return "MODERATELY_WEAK"
        return "WEAK"
