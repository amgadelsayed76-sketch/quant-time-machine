"""Regression tests for the P0 fixes of the 2026-11-15 audit (MP-002, MP-003, MP-004).

Each test below failed on the code as audited (see AUDIT_AND_MAINTENANCE/BUGS_AND_RISKS.md).
No network, no keys: everything is local or mocked.
"""
from __future__ import annotations

import io
import json
import urllib.error
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pandas as pd
import pytest

from quant.data.adx_mcp import ADXProvider
from quant.data.normalizer import normalize
from quant.data.registry import DataRegistry, _build_provider
from quant.data import yahoo   # module access (not `from ... import`) so these tests also load on the old code
from quant.models.bar import BarSeries, Timeframe

fetch_daily = yahoo.fetch_daily

UTC = timezone.utc
GST = timezone(timedelta(hours=4))


def _frame(n: int = 6) -> pd.DataFrame:
    idx = pd.date_range("2025-03-03", periods=n, freq="B", tz="UTC", name="timestamp")
    return pd.DataFrame(
        {"open": 10.0, "high": 11.0, "low": 9.0, "close": 10.5, "volume": 1000.0}, index=idx)


# ── MP-003: bar times ─────────────────────────────────────────────────────────

class TestBarTimes:
    def test_timestamp_column_is_used_not_row_numbers(self):
        df = _frame().reset_index()                        # RangeIndex + 'timestamp' column
        series = BarSeries.from_dataframe(df, "TEST", Timeframe.D1)
        assert [b.timestamp.year for b in series.bars] == [2025] * 6
        assert series.bars[0].timestamp == pd.Timestamp("2025-03-03", tz="UTC")

    def test_datetime_index_is_used(self):
        series = BarSeries.from_dataframe(_frame(), "TEST", Timeframe.D1)
        assert series.bars[0].timestamp.date().isoformat() == "2025-03-03"
        assert series.bars[-1].timestamp.date().isoformat() == "2025-03-10"

    def test_plain_integer_index_is_rejected_not_turned_into_1970(self):
        df = _frame().reset_index(drop=True)
        with pytest.raises(ValueError, match="timestamp"):
            BarSeries.from_dataframe(df, "TEST", Timeframe.D1)

    def test_normalize_keeps_times_of_a_datetime_indexed_frame(self):
        out = normalize(_frame())
        assert "timestamp" in out.columns
        series = BarSeries.from_dataframe(out, "TEST", Timeframe.D1)
        assert series.bars[0].timestamp.year == 2025

    def test_no_bar_is_ever_dated_1970(self):
        for frame in (_frame().reset_index(), normalize(_frame()), _frame()):
            series = BarSeries.from_dataframe(frame, "TEST", Timeframe.D1)
            assert all(b.timestamp.year >= 2000 for b in series.bars)

    def test_dates_survive_the_cache_round_trip(self, tmp_path):
        with patch("quant.data.cache.get_settings") as s:
            s.return_value.data_cache_dir = tmp_path
            from quant.data import cache
            cache.write(normalize(_frame()), "TEST", "1d", "2025-01-01", "2025-12-31", "test")
            back = cache.read("TEST", "1d", "2025-01-01", "2025-12-31", "test", ttl_seconds=3600)
        series = BarSeries.from_dataframe(back, "TEST", Timeframe.D1)
        assert series.bars[0].timestamp.year == 2025
        assert series.to_dataframe().index[0].year == 2025


# ── MP-004: Yahoo ticker spelling ─────────────────────────────────────────────

class TestYahooTicker:
    @pytest.mark.parametrize("given,expected", [
        ("NVDA", "NVDA"), ("nvda", "NVDA"), ("BRK.B", "BRK-B"), ("BF.B", "BF-B"),
        ("EMPOWER.AE", "EMPOWER.AE"), ("FERTIGLB.AD", "FERTIGLB.AD"), ("VOD.L", "VOD-L"),
        ("SHOP.TO", "SHOP.TO"), (" aapl ", "AAPL"),
    ])
    def test_spelling(self, given, expected):
        # note: a one-letter suffix is a share class on Yahoo (BRK-B); '.L' is one letter too, but a
        # London line is not part of this project's universe, so it follows the class-share rule.
        assert yahoo.yahoo_ticker(given) == expected

    def test_fetch_daily_requests_the_exchange_suffix_unchanged(self):
        payload = {"chart": {"result": [{
            "timestamp": [1735689600 + 86400 * i for i in range(3)],
            "meta": {"exchangeTimezoneName": "Asia/Dubai"},
            "indicators": {"quote": [{"open": [1.0, 1.0, 1.0], "high": [1.1, 1.1, 1.1],
                                      "low": [0.9, 0.9, 0.9], "close": [1.0, 1.0, 1.0],
                                      "volume": [10, 10, 10]}]}}], "error": None}}
        seen = []

        class _Resp(io.BytesIO):
            def __enter__(self): return self
            def __exit__(self, *a): return False

        def fake_urlopen(request, timeout=0):
            seen.append(request.full_url)
            return _Resp(json.dumps(payload).encode())

        with patch("quant.data.yahoo.urllib.request.urlopen", fake_urlopen):
            df = fetch_daily("EMPOWER.AE", 1)
        assert "/chart/EMPOWER.AE?" in seen[0] and "EMPOWER-AE" not in seen[0]
        assert len(df) == 3

    def test_symbol_cannot_inject_into_the_url(self):
        seen = []

        def fake_urlopen(request, timeout=0):
            seen.append(request.full_url)
            raise urllib.error.URLError("stop here")

        with patch("quant.data.yahoo.urllib.request.urlopen", fake_urlopen):
            with pytest.raises(ConnectionError):
                fetch_daily("NVDA?range=max&x=", 1)
        # '?' and '&' are percent-encoded inside the symbol part ('=' is kept for symbols like ES=F);
        # the real query string stays range=1y&interval=1d
        assert "/chart/NVDA%3FRANGE=MAX%26X=?range=1y&interval=1d" in seen[0]


# ── MP-002: providers ─────────────────────────────────────────────────────────

class TestProviders:
    def test_us_primary_is_no_longer_the_unresolvable_massive(self):
        cfg = DataRegistry()._cfg["markets"]["us_equities"]
        assert cfg["provider"] == "alpaca"
        assert not cfg.get("fallback")

    def test_massive_stays_registered_but_is_not_the_default(self):
        from quant.data.massive import MassiveProvider
        assert isinstance(_build_provider("massive"), MassiveProvider)


# ── MP-004 / QTM-008: UAE session calendar ───────────────────────────────────

class TestUaeSession:
    @pytest.mark.parametrize("when,expected", [
        (datetime(2026, 11, 16, 10, 0, tzinfo=GST), True),      # Monday 10:00
        (datetime(2026, 11, 20, 14, 59, tzinfo=GST), True),     # Friday 14:59
        (datetime(2026, 11, 20, 15, 1, tzinfo=GST), False),     # Friday after close
        (datetime(2026, 11, 16, 9, 29, tzinfo=GST), False),     # Monday before open
        (datetime(2026, 11, 14, 10, 0, tzinfo=GST), False),     # Saturday
        (datetime(2026, 11, 15, 10, 0, tzinfo=GST), False),     # Sunday (was wrongly "open")
        (datetime(2026, 11, 16, 6, 30, tzinfo=UTC), True),      # Monday 06:30 UTC = 10:30 GST
    ])
    def test_hours_and_days(self, when, expected):
        assert ADXProvider.is_session_open(when) is expected
