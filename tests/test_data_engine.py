"""Phase 2 tests — Data Engine (all mocked, no live API calls)."""
from __future__ import annotations

import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from quant.models.bar import BarSeries, Timeframe


# ── Helpers ───────────────────────────────────────────────────────────────────

def _ohlcv_df(n: int = 10) -> pd.DataFrame:
    base = datetime(2024, 1, 2, tzinfo=timezone.utc)
    rows = []
    price = 100.0
    for i in range(n):
        rows.append({
            "timestamp": base.replace(day=base.day + i),
            "open": price, "high": price + 2, "low": price - 1,
            "close": price + 1, "volume": 1_000_000.0,
        })
        price += 0.5
    return pd.DataFrame(rows)


def _bar_series(n: int = 10) -> BarSeries:
    df = _ohlcv_df(n)
    return BarSeries.from_dataframe(df, "AAPL", Timeframe.D1, source="test")


# ── Cache ──────────────────────────────────────────────────────────────────────

class TestCache:
    def test_cache_miss_returns_none(self, tmp_path):
        with patch("quant.data.cache.get_settings") as mock_s:
            mock_s.return_value.data_cache_dir = tmp_path
            from quant.data import cache
            result = cache.read("AAPL", "1d", "2024-01-01", "2024-12-31", "test", ttl_seconds=3600)
            assert result is None

    def test_cache_write_then_read(self, tmp_path):
        with patch("quant.data.cache.get_settings") as mock_s:
            mock_s.return_value.data_cache_dir = tmp_path
            from quant.data import cache
            df = _ohlcv_df()
            cache.write(df, "AAPL", "1d", "2024-01-01", "2024-12-31", "test")
            result = cache.read("AAPL", "1d", "2024-01-01", "2024-12-31", "test", ttl_seconds=3600)
            assert result is not None
            assert len(result) == len(df)

    def test_cache_expired_returns_none(self, tmp_path):
        with patch("quant.data.cache.get_settings") as mock_s:
            mock_s.return_value.data_cache_dir = tmp_path
            from quant.data import cache
            df = _ohlcv_df()
            cache.write(df, "AAPL", "1d", "2024-01-01", "2024-12-31", "test")
            # TTL = 0 means immediately expired
            result = cache.read("AAPL", "1d", "2024-01-01", "2024-12-31", "test", ttl_seconds=0)
            assert result is None

    def test_cache_invalidate(self, tmp_path):
        with patch("quant.data.cache.get_settings") as mock_s:
            mock_s.return_value.data_cache_dir = tmp_path
            from quant.data import cache
            df = _ohlcv_df()
            cache.write(df, "AAPL", "1d", "2024-01-01", "2024-12-31", "test")
            cache.invalidate("AAPL", "1d", "2024-01-01", "2024-12-31", "test")
            result = cache.read("AAPL", "1d", "2024-01-01", "2024-12-31", "test")
            assert result is None


# ── Normalizer ────────────────────────────────────────────────────────────────

class TestNormalizer:
    def test_uppercase_columns_normalized(self):
        from quant.data.normalizer import normalize
        df = _ohlcv_df()
        df.columns = df.columns.str.upper()
        result = normalize(df)
        assert "close" in result.columns

    def test_sorted_by_timestamp(self):
        from quant.data.normalizer import normalize
        df = _ohlcv_df(5)
        df = df.iloc[::-1].reset_index(drop=True)  # reverse order
        result = normalize(df)
        ts = pd.to_datetime(result["timestamp"])
        assert (ts.diff().dropna() >= pd.Timedelta(0)).all()

    def test_missing_column_raises(self):
        from quant.data.normalizer import normalize
        df = _ohlcv_df().drop(columns=["volume"])
        with pytest.raises(ValueError, match="Missing required columns"):
            normalize(df)


# ── Massive provider ──────────────────────────────────────────────────────────

class TestMassiveProvider:
    def test_no_key_raises_env_error(self, monkeypatch):
        monkeypatch.setenv("MASSIVE_API_KEY", "")
        from quant.config import clear_cache
        clear_cache()
        from quant.data.massive import MassiveProvider
        p = MassiveProvider()
        with pytest.raises(EnvironmentError, match="MASSIVE_API_KEY"):
            p._fetch_from_api("AAPL", "1d", "2024-01-01", "2024-12-31")

    def test_fetch_raises_unavailable(self, monkeypatch):
        # RC5 QTM-001: Massive endpoint unverified (NXDOMAIN) — fetch must raise
        # DataUnavailableError immediately without touching the network or cache.
        monkeypatch.setenv("MASSIVE_API_KEY", "test-key")
        from quant.config import clear_cache
        clear_cache()
        from quant.data.massive import MassiveProvider
        from quant.data.exceptions import DataUnavailableError, DataAvailability
        p = MassiveProvider()
        with pytest.raises(DataUnavailableError) as exc_info:
            p.fetch("AAPL", Timeframe.D1, "2024-01-01", "2024-12-31")
        assert exc_info.value.availability == DataAvailability.UNAVAILABLE
        assert exc_info.value.provider == "massive"

    def test_api_404_raises(self, monkeypatch):
        monkeypatch.setenv("MASSIVE_API_KEY", "test-key")
        from quant.config import clear_cache
        clear_cache()

        mock_resp = MagicMock()
        mock_resp.status_code = 404
        mock_resp.ok = False

        from quant.data.massive import MassiveProvider
        p = MassiveProvider()
        with pytest.raises(ValueError, match="not found"):
            p._check_response(mock_resp, "FAKE")

    def test_rename_columns(self):
        from quant.data.massive import MassiveProvider
        df = pd.DataFrame({"t": ["2024-01-02"], "o": [100], "h": [105],
                           "l": [98], "c": [103], "v": [1_000_000]})
        renamed = MassiveProvider._rename_columns(df)
        assert "timestamp" in renamed.columns
        assert "close" in renamed.columns


# ── Alpaca provider ───────────────────────────────────────────────────────────

class TestAlpacaProvider:
    def test_no_key_raises_env_error(self, monkeypatch):
        monkeypatch.setenv("ALPACA_API_KEY", "")
        monkeypatch.setenv("ALPACA_SECRET_KEY", "")
        from quant.config import clear_cache
        clear_cache()
        from quant.data.alpaca import AlpacaProvider
        p = AlpacaProvider()
        with pytest.raises(EnvironmentError, match="ALPACA"):
            p._fetch_from_api("AAPL", "1d", "2024-01-01", "2024-12-31")

    def test_fetch_uses_cache(self, monkeypatch):
        monkeypatch.setenv("ALPACA_API_KEY", "pk-test")
        monkeypatch.setenv("ALPACA_SECRET_KEY", "sk-test")
        from quant.config import clear_cache
        clear_cache()

        df = _ohlcv_df()
        with patch("quant.data.alpaca.cache_layer.read", return_value=df):
            from quant.data.alpaca import AlpacaProvider
            p = AlpacaProvider()
            result = p.fetch("AAPL", Timeframe.D1, "2024-01-01", "2024-12-31")
            assert isinstance(result, BarSeries)
            assert len(result.bars) == len(df)


# ── ADX provider ──────────────────────────────────────────────────────────────

class TestADXProvider:
    def test_fetch_raises_not_implemented(self, monkeypatch):
        # RC5 QTM-003: ADX is a stub — must raise DataUnavailableError(NOT_IMPLEMENTED)
        # regardless of whether an API key is set.
        monkeypatch.setenv("ADX_API_KEY", "")
        from quant.config import clear_cache
        clear_cache()
        from quant.data.adx_mcp import ADXProvider
        from quant.data.exceptions import DataUnavailableError, DataAvailability
        p = ADXProvider()
        with pytest.raises(DataUnavailableError) as exc_info:
            p._fetch_from_mcp("FERTIGLB", "1d", "2024-01-01", "2024-12-31")
        assert exc_info.value.availability == DataAvailability.NOT_IMPLEMENTED
        assert exc_info.value.provider == "adx_mcp"

    def test_session_check_returns_bool(self):
        from quant.data.adx_mcp import ADXProvider
        result = ADXProvider.is_session_open()
        assert isinstance(result, bool)


# ── Registry ──────────────────────────────────────────────────────────────────

class TestDataRegistry:
    def test_us_market_detected(self):
        from quant.data.registry import DataRegistry
        r = DataRegistry()
        assert r._market_for_symbol("AAPL") == "us_equities"
        assert r._market_for_symbol("NVDA") == "us_equities"

    def test_uae_market_detected(self):
        from quant.data.registry import DataRegistry
        r = DataRegistry()
        assert r._market_for_symbol("FERTIGLB") == "uae_equities"
        assert r._market_for_symbol("EMPOWER") == "uae_equities"

    def test_fallback_on_missing_key(self, monkeypatch, tmp_path):
        monkeypatch.setenv("MASSIVE_API_KEY", "")
        monkeypatch.setenv("ALPACA_API_KEY", "pk-test")
        monkeypatch.setenv("ALPACA_SECRET_KEY", "sk-test")
        from quant.config import clear_cache
        clear_cache()

        df = _ohlcv_df()
        with patch("quant.data.alpaca.cache_layer.read", return_value=df):
            from quant.data.registry import DataRegistry
            r = DataRegistry()
            # 2026-11-15: markets.yaml no longer lists massive as primary (its endpoint does not resolve),
            # so the primary->fallback path is tested with an explicit massive/alpaca configuration.
            r._cfg = {"markets": {"us_equities": {"provider": "massive", "fallback": "alpaca"}}}
            result = r.fetch("AAPL", Timeframe.D1, "2024-01-01", "2024-12-31", "us_equities")
            assert isinstance(result, BarSeries)
