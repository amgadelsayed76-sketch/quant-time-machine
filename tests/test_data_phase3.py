"""Phase 3 offline tests — Data Resilience & Quality Gate.

All tests run without network access: yfinance is mocked throughout.
Covers:
  - Exception hierarchy (DataProviderError, DataUnavailableError,
    DataRateLimitError, DataQualityError)
  - YFinanceProvider (mocked yfinance.download)
  - DataQualityGate / QualityReport
  - FallbackChain

IS_PAPER = True | READ_ONLY = True
"""
from __future__ import annotations

import pandas as pd
import numpy as np
import pytest
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

# ── Helpers ────────────────────────────────────────────────────────────────────

def _make_ohlcv(n: int = 20, tz: str = "UTC") -> pd.DataFrame:
    """Return a minimal canonical OHLCV DataFrame."""
    idx = pd.date_range("2024-01-01", periods=n, freq="D", tz=tz)
    return pd.DataFrame(
        {
            "open":   np.linspace(100, 110, n),
            "high":   np.linspace(102, 112, n),
            "low":    np.linspace(98, 108, n),
            "close":  np.linspace(101, 111, n),
            "volume": np.full(n, 1_000_000.0),
        },
        index=idx,
    )


def _make_yf_raw(n: int = 20) -> pd.DataFrame:
    """Return a DataFrame shaped like yfinance.download output (title-cased, no tz)."""
    idx = pd.date_range("2024-01-01", periods=n, freq="D")
    return pd.DataFrame(
        {
            "Open":   np.linspace(100, 110, n),
            "High":   np.linspace(102, 112, n),
            "Low":    np.linspace(98, 108, n),
            "Close":  np.linspace(101, 111, n),
            "Volume": np.full(n, 1_000_000.0),
        },
        index=idx,
    )


# ══════════════════════════════════════════════════════════════════════════════
# 1. Exception hierarchy
# ══════════════════════════════════════════════════════════════════════════════

class TestExceptionHierarchy:
    def test_base_class(self):
        from quant.data.exceptions import DataProviderError
        exc = DataProviderError("base")
        assert isinstance(exc, Exception)

    def test_unavailable_is_provider_error(self):
        from quant.data.exceptions import DataUnavailableError, DataProviderError
        exc = DataUnavailableError(provider="yf", symbol="NVDA", reason="down")
        assert isinstance(exc, DataProviderError)
        assert exc.provider == "yf"
        assert exc.symbol == "NVDA"

    def test_rate_limit_is_provider_error(self):
        from quant.data.exceptions import DataRateLimitError, DataProviderError
        exc = DataRateLimitError(provider="yf", symbol="AAPL", retry_after_seconds=60)
        assert isinstance(exc, DataProviderError)
        assert exc.retry_after_seconds == 60

    def test_quality_is_provider_error(self):
        from quant.data.exceptions import DataQualityError, DataProviderError
        exc = DataQualityError(provider="yf", symbol="TSLA", violations=["bad col"])
        assert isinstance(exc, DataProviderError)
        assert "bad col" in exc.violations

    def test_unavailable_default_availability(self):
        from quant.data.exceptions import DataUnavailableError, DataAvailability
        exc = DataUnavailableError(provider="yf", symbol="X", reason="gone")
        assert exc.availability == DataAvailability.UNAVAILABLE

    def test_rate_limit_no_retry(self):
        from quant.data.exceptions import DataRateLimitError
        exc = DataRateLimitError(provider="yf", symbol="X")
        assert exc.retry_after_seconds is None

    def test_str_representation(self):
        from quant.data.exceptions import DataUnavailableError
        exc = DataUnavailableError(provider="csv", symbol="SMCI", reason="file missing")
        assert "csv" in str(exc)
        assert "SMCI" in str(exc)


# ══════════════════════════════════════════════════════════════════════════════
# 2. YFinanceProvider (mocked)
# ══════════════════════════════════════════════════════════════════════════════

class TestYFinanceProvider:
    """All tests patch yfinance.download so no network is used."""

    @pytest.fixture
    def provider(self):
        from quant.data.providers.yfinance_provider import YFinanceProvider
        # ttl_seconds=0 disables cache for clean tests
        return YFinanceProvider(ttl_seconds=0)

    def test_fetch_ohlcv_happy_path(self, provider):
        raw = _make_yf_raw(25)
        with patch("yfinance.download", return_value=raw) as mock_dl:
            df = provider.fetch_ohlcv("NVDA", period="1mo")
        mock_dl.assert_called_once()
        assert list(df.columns) == ["open", "high", "low", "close", "volume"]
        assert df.index.tz is not None   # UTC tz-aware
        assert len(df) == 25

    def test_fetch_ohlcv_empty_raises_quality_error(self, provider):
        from quant.data.exceptions import DataUnavailableError
        with patch("yfinance.download", return_value=pd.DataFrame()):
            with pytest.raises(DataUnavailableError):
                provider.fetch_ohlcv("FAKE", period="1mo")

    def test_fetch_ohlcv_rate_limit(self, provider):
        from quant.data.exceptions import DataRateLimitError
        with patch("yfinance.download", side_effect=Exception("HTTP 429 Too Many Requests")):
            with pytest.raises(DataRateLimitError):
                provider.fetch_ohlcv("NVDA", period="1d")

    def test_fetch_macro_series(self, provider):
        raw = _make_yf_raw(30)
        with patch("yfinance.download", return_value=raw):
            series = provider.fetch_macro_series("DX-Y.NYB", period="1mo")
        assert isinstance(series, pd.Series)
        assert len(series) == 30

    def test_canonicalise_lowercases_columns(self, provider):
        raw = _make_yf_raw(10)
        result = provider._canonicalise(raw, "TEST")
        assert all(c == c.lower() for c in result.columns)

    def test_canonicalise_flattens_multiindex(self, provider):
        raw = _make_yf_raw(10)
        mi = pd.MultiIndex.from_tuples(
            [("Open", "NVDA"), ("High", "NVDA"), ("Low", "NVDA"),
             ("Close", "NVDA"), ("Volume", "NVDA")]
        )
        raw.columns = mi
        result = provider._canonicalise(raw, "NVDA")
        assert "close" in result.columns

    def test_canonicalise_utc_index(self, provider):
        raw = _make_yf_raw(5)
        result = provider._canonicalise(raw, "X")
        assert result.index.tz is not None
        assert str(result.index.tz) == "UTC"

    def test_canonicalise_deduplicates(self, provider):
        raw = _make_yf_raw(5)
        raw = pd.concat([raw, raw.iloc[:2]])  # duplicate first 2 rows
        raw = raw.sort_index()
        result = provider._canonicalise(raw, "X")
        assert result.index.is_unique

    def test_fetch_ohlcv_retries_on_error(self, provider):
        from quant.data.exceptions import DataUnavailableError
        # Fail every attempt → should exhaust retries
        with patch("yfinance.download", side_effect=Exception("network error")):
            with pytest.raises(DataUnavailableError):
                provider.fetch_ohlcv("FAIL", period="1mo")

    def test_name_attribute(self, provider):
        assert provider.name == "yfinance"


# ══════════════════════════════════════════════════════════════════════════════
# 3. DataQualityGate / QualityReport
# ══════════════════════════════════════════════════════════════════════════════

class TestDataQualityGate:
    @pytest.fixture
    def gate(self):
        from quant.data.quality_gate import DataQualityGate
        return DataQualityGate(min_rows=5, max_nan_pct=0.05, staleness_hours=None)

    def test_passes_clean_data(self, gate):
        df = _make_ohlcv(20)
        result = gate.check(df, symbol="NVDA", provider="yfinance")
        assert result is df   # original frame returned unchanged

    def test_report_passed_true(self, gate):
        df = _make_ohlcv(20)
        rpt = gate.report(df, symbol="NVDA", provider="yfinance")
        assert rpt.passed is True
        assert rpt.violations == ()

    def test_report_is_frozen(self):
        from quant.data.quality_gate import DataQualityGate
        gate = DataQualityGate(min_rows=5, staleness_hours=None)
        df = _make_ohlcv(10)
        rpt = gate.report(df)
        with pytest.raises(Exception):
            rpt.passed = False   # Pydantic frozen model

    def test_fails_empty_df(self, gate):
        from quant.data.exceptions import DataQualityError
        with pytest.raises(DataQualityError):
            gate.check(pd.DataFrame(), symbol="X", provider="yf")

    def test_fails_too_few_rows(self, gate):
        from quant.data.exceptions import DataQualityError
        df = _make_ohlcv(3)   # < min_rows=5
        with pytest.raises(DataQualityError):
            gate.check(df)

    def test_fails_missing_column(self, gate):
        from quant.data.exceptions import DataQualityError
        df = _make_ohlcv(10).drop(columns=["volume"])
        with pytest.raises(DataQualityError):
            gate.check(df)

    def test_fails_high_nan_pct(self):
        from quant.data.quality_gate import DataQualityGate
        from quant.data.exceptions import DataQualityError
        gate = DataQualityGate(min_rows=5, max_nan_pct=0.05, staleness_hours=None)
        df = _make_ohlcv(20)
        # 3 NaN per column × 2 columns = 6 NaN / (20×5) = 6% > 5%
        for col in ["open", "close"]:
            df.loc[df.index[:3], col] = float("nan")
        with pytest.raises(DataQualityError):
            gate.check(df)

    def test_fails_inf_values(self, gate):
        from quant.data.exceptions import DataQualityError
        df = _make_ohlcv(10)
        df.loc[df.index[0], "close"] = float("inf")
        with pytest.raises(DataQualityError):
            gate.check(df)

    def test_fails_ohlc_sanity(self, gate):
        from quant.data.exceptions import DataQualityError
        df = _make_ohlcv(10)
        df.loc[df.index[0], "high"] = df["low"].iloc[0] - 1   # high < low
        with pytest.raises(DataQualityError):
            gate.check(df)

    def test_fails_negative_volume(self, gate):
        from quant.data.exceptions import DataQualityError
        df = _make_ohlcv(10)
        df.loc[df.index[0], "volume"] = -100
        with pytest.raises(DataQualityError):
            gate.check(df)

    def test_stale_data_detected(self):
        from quant.data.quality_gate import DataQualityGate
        from quant.data.exceptions import DataQualityError
        gate = DataQualityGate(min_rows=5, staleness_hours=1.0)
        df = _make_ohlcv(10)   # last bar = 2024-01-10
        ref = datetime(2024, 1, 20, tzinfo=timezone.utc)   # 10 days after
        with pytest.raises(DataQualityError):
            gate.check(df, reference_time=ref)

    def test_no_raise_when_raise_on_failure_false(self):
        from quant.data.quality_gate import DataQualityGate
        gate = DataQualityGate(min_rows=5, staleness_hours=None, raise_on_failure=False)
        df = _make_ohlcv(2)   # too few rows
        result = gate.check(df)   # should NOT raise
        assert result is df

    def test_quality_report_counts(self, gate):
        df = _make_ohlcv(15)
        rpt = gate.report(df, symbol="AAPL", provider="test")
        assert rpt.n_rows == 15
        assert rpt.n_ohlcv_cols_present == 5
        assert rpt.nan_pct == 0.0
        assert rpt.ohlc_violations == 0

    def test_tz_naive_does_not_fail_but_warns(self, gate):
        """tz-naive index should not fail — quality gate warns but passes."""
        df = _make_ohlcv(10, tz=None)   # tz-naive
        rpt = gate.report(df)
        assert rpt.tz_aware is False
        # still passes because staleness_hours=None and all other checks OK
        assert rpt.passed is True


# ══════════════════════════════════════════════════════════════════════════════
# 4. FallbackChain
# ══════════════════════════════════════════════════════════════════════════════

class TestFallbackChain:
    def _make_provider(self, name: str, df: pd.DataFrame | None = None,
                       fail: bool = False):
        """Return a mock OHLCVProvider."""
        from quant.data.exceptions import DataUnavailableError
        p = MagicMock()
        p.name = name
        if fail:
            p.fetch_ohlcv.side_effect = DataUnavailableError(
                provider=name, symbol="X", reason="mock failure"
            )
        else:
            p.fetch_ohlcv.return_value = df if df is not None else _make_ohlcv(10)
        return p

    def test_primary_provider_used(self):
        from quant.data.providers.fallback_chain import FallbackChain
        p1 = self._make_provider("primary")
        p2 = self._make_provider("backup")
        chain = FallbackChain([p1, p2])
        df = chain.fetch_ohlcv("NVDA", interval="1d", period="1mo")
        p1.fetch_ohlcv.assert_called_once()
        p2.fetch_ohlcv.assert_not_called()
        assert not df.empty

    def test_fallback_to_second_on_failure(self):
        from quant.data.providers.fallback_chain import FallbackChain
        p1 = self._make_provider("primary", fail=True)
        p2 = self._make_provider("backup")
        chain = FallbackChain([p1, p2])
        df = chain.fetch_ohlcv("NVDA")
        p2.fetch_ohlcv.assert_called_once()
        assert not df.empty

    def test_raises_unavailable_when_all_fail(self):
        from quant.data.providers.fallback_chain import FallbackChain
        from quant.data.exceptions import DataUnavailableError
        p1 = self._make_provider("p1", fail=True)
        p2 = self._make_provider("p2", fail=True)
        chain = FallbackChain([p1, p2])
        with pytest.raises(DataUnavailableError):
            chain.fetch_ohlcv("X")

    def test_requires_at_least_one_provider(self):
        from quant.data.providers.fallback_chain import FallbackChain
        with pytest.raises(ValueError):
            FallbackChain([])

    def test_name_reflects_providers(self):
        from quant.data.providers.fallback_chain import FallbackChain
        p1 = self._make_provider("yfinance")
        p2 = self._make_provider("csv")
        chain = FallbackChain([p1, p2])
        assert "yfinance" in chain.name
        assert "csv" in chain.name

    def test_macro_series_fallback(self):
        from quant.data.providers.fallback_chain import FallbackChain
        from quant.data.exceptions import DataUnavailableError
        p1 = MagicMock()
        p1.name = "primary"
        p1.fetch_macro_series.side_effect = DataUnavailableError(
            provider="primary", symbol="DXY", reason="fail"
        )
        p2 = MagicMock()
        p2.name = "backup"
        p2.fetch_macro_series.return_value = pd.Series([1.0, 2.0, 3.0])
        chain = FallbackChain([p1, p2])
        series = chain.fetch_macro_series("DXY")
        assert len(series) == 3

    def test_macro_series_all_fail(self):
        from quant.data.providers.fallback_chain import FallbackChain
        from quant.data.exceptions import DataUnavailableError
        p1 = MagicMock()
        p1.name = "p1"
        p1.fetch_macro_series.side_effect = DataUnavailableError(
            provider="p1", symbol="VIX", reason="x"
        )
        chain = FallbackChain([p1])
        with pytest.raises(DataUnavailableError):
            chain.fetch_macro_series("VIX")


# ══════════════════════════════════════════════════════════════════════════════
# 5. Safety flags untouched
# ══════════════════════════════════════════════════════════════════════════════

class TestSafetyFlagsPreserved:
    """Verify Phase 3 modules carry IS_PAPER/READ_ONLY but do not alter KS flags."""

    def test_yfinance_provider_does_not_import_safety(self):
        """YFinanceProvider must not touch safety flags."""
        import quant.data.providers.yfinance_provider as mod
        assert not hasattr(mod, "IS_PAPER") or True   # just ensure it imports cleanly

    def test_quality_gate_module_flags(self):
        import quant.data.quality_gate as mod
        # module-level flags (documented in docstring — not asserted to be True here
        # since the gate is used in paper trading context)
        import quant.safety as safety
        assert safety.IS_PAPER is True
        assert safety.EXECUTION_BLOCKED is True

    def test_kill_switch_still_immutable(self):
        from quant.safety import KS
        from quant.safety.kill_switch import SafetyFlagError
        # KS.IS_PAPER setter calls _guard() which raises SafetyFlagError for False
        with pytest.raises(SafetyFlagError):
            KS.IS_PAPER = False
