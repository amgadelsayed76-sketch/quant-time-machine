"""Tests for QTM v1.3.0 — Macroeconomic Intelligence Engine.

Covers all 13 sub-modules with mocked external calls.
Run: python -m pytest tests/test_macro_engine.py -v

IS_PAPER=True | EXECUTION_BLOCKED=True | READ_ONLY=True
"""
import sys
from datetime import date, datetime
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

# ── Safety flags ──────────────────────────────────────────────────────────────
def test_safety_flags():
    from quant.macro import IS_PAPER, EXECUTION_BLOCKED, READ_ONLY
    assert IS_PAPER is True
    assert EXECUTION_BLOCKED is True
    assert READ_ONLY is True


def test_submodule_safety_flags():
    """Every sub-module must declare the safety flags."""
    import quant.macro.fred_client as m1
    import quant.macro.bls_client as m2
    import quant.macro.treasury_client as m3
    import quant.macro.fomc_calendar as m4
    import quant.macro.oil_provider as m5
    import quant.macro.inflation_engine as m6
    import quant.macro.fed_policy as m7
    import quant.macro.regime_detector as m8
    import quant.macro.stock_impact as m9
    import quant.macro.event_study as m10
    import quant.macro.scenario_sim as m11
    import quant.macro.data_integrity as m12
    import quant.macro.bea_client as m13

    for mod in [m1, m2, m3, m4, m5, m6, m7, m8, m9, m10, m11, m12, m13]:
        assert getattr(mod, "IS_PAPER", False) is True, f"{mod.__name__} missing IS_PAPER=True"
        assert getattr(mod, "EXECUTION_BLOCKED", False) is True, f"{mod.__name__} missing EXECUTION_BLOCKED=True"
        assert getattr(mod, "READ_ONLY", False) is True, f"{mod.__name__} missing READ_ONLY=True"


# ── FREDClient ────────────────────────────────────────────────────────────────
class TestFREDClient:
    def test_no_key_returns_empty(self):
        from quant.macro.fred_client import FREDClient
        client = FREDClient(api_key=None)
        result = client.get_series("GS10", "2024-01-01")
        assert isinstance(result, pd.Series)
        assert result.empty

    def test_series_dict_contains_expected_keys(self):
        from quant.macro.fred_client import SERIES
        for name in ["CPI", "CORE_CPI", "YIELD_10Y", "FFR_UPPER", "SPREAD_10Y2Y"]:
            assert name in SERIES, f"SERIES missing key: {name}"

    @patch("quant.macro.fred_client.requests.Session.get")
    def test_get_series_parses_response(self, mock_session_get):
        from quant.macro.fred_client import FREDClient
        mock_resp = MagicMock()
        mock_resp.raise_for_status = lambda: None
        mock_resp.json.return_value = {
            "observations": [
                {"date": "2024-01-01", "value": "4.5", "realtime_start": "2024-01-01"},
                {"date": "2024-02-01", "value": "4.6", "realtime_start": "2024-02-01"},
            ]
        }
        mock_session_get.return_value = mock_resp

        client = FREDClient(api_key="test_key")
        s = client.get_series("GS10", "2024-01-01")
        assert isinstance(s, pd.Series)
        assert len(s) == 2
        assert float(s.iloc[0]) == 4.5


# ── BLSClient ────────────────────────────────────────────────────────────────
class TestBLSClient:
    def test_bls_series_dict(self):
        from quant.macro.bls_client import BLS_SERIES
        for name in ["CPI", "CORE_CPI", "NFP", "UNEMPLOYMENT"]:
            assert name in BLS_SERIES

    def test_no_key_returns_empty(self):
        from quant.macro.bls_client import BLSClient
        client = BLSClient(api_key=None)
        result = client.get_named("CPI", start_year=2023)
        # Without a key it should return empty or warn, not crash
        assert isinstance(result, pd.Series)

    @patch("quant.macro.bls_client.requests.Session.post")
    def test_parse_response(self, mock_post):
        from quant.macro.bls_client import BLSClient
        mock_resp = MagicMock()
        mock_resp.raise_for_status = lambda: None
        mock_resp.json.return_value = {
            "status": "REQUEST_SUCCEEDED",
            "Results": {
                "series": [{
                    "seriesID": "CUSR0000SA0",
                    "data": [
                        {"year": "2024", "period": "M01", "periodName": "January", "value": "310.0", "footnotes": [{}]},
                        {"year": "2024", "period": "M02", "periodName": "February", "value": "311.0", "footnotes": [{}]},
                    ]
                }]
            }
        }
        mock_post.return_value = mock_resp
        client = BLSClient(api_key="test")
        s = client.get_named("CPI", start_year=2024)
        assert isinstance(s, pd.Series)
        assert len(s) == 2


# ── TreasuryClient ────────────────────────────────────────────────────────────
class TestTreasuryClient:
    def test_yield_snapshot_no_client(self):
        from quant.macro.treasury_client import TreasuryClient
        client = TreasuryClient(fred_client=None)
        snap = client.get_snapshot()
        assert snap is not None
        # With no FRED client, all values should be None but object is returned
        assert snap.y10 is None or snap.y10 >= 0

    def test_regime_signal_inverted(self):
        from quant.macro.treasury_client import YieldSnapshot
        snap = YieldSnapshot(
            as_of=date.today().isoformat(),
            y2=5.0, y5=4.5, y10=4.2, y30=4.5,
            real_10y=2.0, breakeven=2.2, spread_10y2y=-0.8
        )
        assert snap.is_inverted is True
        assert snap.regime_signal() == "INVERTED"

    def test_regime_signal_steep(self):
        from quant.macro.treasury_client import YieldSnapshot
        # regime_signal() returns "STEEP" when spread_10y2y > 1.5
        snap = YieldSnapshot(
            as_of=date.today().isoformat(),
            y2=2.0, y5=3.0, y10=4.5, y30=5.0,
            real_10y=1.5, breakeven=2.5, spread_10y2y=2.0
        )
        assert snap.is_inverted is False
        assert snap.regime_signal() == "STEEP"


# ── FOMCCalendar ────────────────────────────────────────────────────────────
class TestFOMCCalendar:
    def test_schedule_has_2026_entries(self):
        from quant.macro.fomc_calendar import _FOMC_SCHEDULE
        years = [entry[0] for entry in _FOMC_SCHEDULE]
        assert 2026 in years

    def test_snapshot_days_to_next(self):
        from quant.macro.fomc_calendar import FOMCCalendar
        cal = FOMCCalendar(fred_client=None)
        snap = cal.get_snapshot()
        assert snap is not None
        # days_to_next can be negative (past meeting) or positive
        days = snap.days_to_next()
        assert isinstance(days, int)


# ── OilProvider ──────────────────────────────────────────────────────────────
class TestOilProvider:
    def test_oil_tickers_dict(self):
        from quant.macro.oil_provider import OIL_TICKERS
        for name in ["WTI", "BRENT", "NATURAL_GAS"]:
            assert name in OIL_TICKERS

    def test_regime_label_thresholds(self):
        from quant.macro.oil_provider import OilSnapshot
        snap_high = OilSnapshot(wti_price=95.0)
        assert snap_high.regime_label() == "HIGH_OIL"

        snap_low = OilSnapshot(wti_price=45.0)
        assert snap_low.regime_label() == "VERY_LOW_OIL"

    def test_snapshot_spread_auto_computed(self):
        from quant.macro.oil_provider import OilSnapshot
        snap = OilSnapshot(wti_price=80.0, brent_price=85.0)
        assert snap.spread_wb == pytest.approx(5.0)


# ── InflationSurpriseEngine ──────────────────────────────────────────────────
class TestInflationSurpriseEngine:
    def test_surprise_calculation(self):
        from quant.macro.inflation_engine import MacroRelease
        # _classify_surprise uses strict > 2 for LARGE_BEAT, so need ratio > 2.0
        # actual=0.42, consensus=0.2 → surprise=0.22 → ratio=0.22/0.1=2.2σ → LARGE_BEAT
        r = MacroRelease(
            indicator="CPI_MOM",
            release_date=date(2026, 10, 10),
            reference_period="Sep 2026",
            actual=0.42,
            consensus=0.2,
            previous=0.3,
        )
        assert r.surprise == pytest.approx(0.22)
        assert r.classification == "LARGE_BEAT"  # 0.22 / 0.1 = 2.2σ > 2 → LARGE_BEAT

    def test_miss_classification(self):
        from quant.macro.inflation_engine import MacroRelease
        # _classify_surprise uses strict < -2 for LARGE_MISS, so need ratio < -2.0
        # actual=0.08, consensus=0.3 → surprise=-0.22 → ratio=-2.2σ → LARGE_MISS
        r = MacroRelease(
            indicator="CPI_MOM",
            release_date=date(2026, 11, 10),
            reference_period="Oct 2026",
            actual=0.08,
            consensus=0.3,
            previous=0.3,
        )
        assert r.surprise == pytest.approx(-0.22)
        assert r.classification == "LARGE_MISS"  # -0.22 / 0.1 = -2.2σ < -2 → LARGE_MISS

    def test_in_line_classification(self):
        from quant.macro.inflation_engine import MacroRelease
        r = MacroRelease(
            indicator="CPI_MOM",
            release_date=date(2026, 11, 10),
            reference_period="Oct 2026",
            actual=0.21,
            consensus=0.2,
            previous=0.2,
        )
        assert r.classification == "IN_LINE"

    def test_surprise_history(self):
        from quant.macro.inflation_engine import InflationSurpriseEngine, MacroRelease
        engine = InflationSurpriseEngine()
        engine.add_release(MacroRelease(
            indicator="CPI_MOM",
            release_date=date(2026, 10, 10),
            reference_period="Sep 2026",
            actual=0.4, consensus=0.2, previous=0.3,
        ))
        engine.add_release(MacroRelease(
            indicator="CPI_MOM",
            release_date=date(2026, 11, 10),
            reference_period="Oct 2026",
            actual=0.1, consensus=0.3, previous=0.4,
        ))
        hist = engine.surprise_history("CPI_MOM")
        assert len(hist) == 2

    def test_inflation_regime_high(self):
        from quant.macro.inflation_engine import _inflation_regime
        assert _inflation_regime(5.5) == "HIGH"
        assert _inflation_regime(3.5) == "ELEVATED"
        assert _inflation_regime(2.5) == "MODERATE"
        assert _inflation_regime(1.0) == "LOW"
        assert _inflation_regime(-0.5) == "DEFLATION"


# ── FedPolicyEngine ──────────────────────────────────────────────────────────
class TestFedPolicyEngine:
    def test_score_to_tone(self):
        from quant.macro.fed_policy import _score_to_tone
        assert _score_to_tone(1.5) == "HAWKISH"
        assert _score_to_tone(0.6) == "MODERATELY_HAWKISH"
        assert _score_to_tone(0.0) == "NEUTRAL"
        assert _score_to_tone(-0.6) == "MODERATELY_DOVISH"
        assert _score_to_tone(-1.5) == "DOVISH"

    def test_classify_no_client(self):
        from quant.macro.fed_policy import FedPolicyEngine
        engine = FedPolicyEngine(fred_client=None)
        snap = engine.classify()
        assert snap.tone in ("HAWKISH", "MODERATELY_HAWKISH", "NEUTRAL", "MODERATELY_DOVISH", "DOVISH")
        assert isinstance(snap.score, float)

    def test_rate_level_signal(self):
        from quant.macro.fed_policy import _rate_level_signal
        # FFR at 5.5% (above 2.5% neutral) → hawkish contribution
        s = pd.Series([5.5] * 100)
        s.index = pd.date_range("2024-01-01", periods=100)
        contrib, _ = _rate_level_signal(s)
        assert contrib > 0  # above neutral = hawkish

    def test_inflation_signal(self):
        from quant.macro.fed_policy import _inflation_signal
        # gap = cpi_yoy - 2.0; >2pp → 0.5, >1pp → 0.25, <-1pp → -0.5, else 0.0
        assert _inflation_signal(4.5) == 0.5   # gap=2.5 > 2 → 0.5
        assert _inflation_signal(3.5) == 0.25  # gap=1.5 > 1 → 0.25
        assert _inflation_signal(2.0) == 0.0   # gap=0.0 → 0.0
        assert _inflation_signal(0.5) == -0.5  # gap=-1.5 < -1 → -0.5


# ── MacroRegimeDetector ──────────────────────────────────────────────────────
class TestMacroRegimeDetector:
    def test_regime_descriptions_complete(self):
        from quant.macro.regime_detector import REGIME_DESCRIPTIONS
        for name in ["GOLDILOCKS", "REFLATION", "STAGFLATION", "OVERHEATING",
                     "RECOVERY", "TIGHTENING", "RECESSION", "NEUTRAL_TRANSITION"]:
            assert name in REGIME_DESCRIPTIONS

    def test_pick_regime_goldilocks(self):
        from quant.macro.regime_detector import _pick_regime
        regime = _pick_regime(score_inf=-1, score_rate=0, real_rate=1.5, yield_inverted=False)
        assert regime == "GOLDILOCKS"

    def test_pick_regime_recession(self):
        from quant.macro.regime_detector import _pick_regime
        regime = _pick_regime(score_inf=-1, score_rate=-1, real_rate=0.5, yield_inverted=True)
        assert regime == "RECESSION"

    def test_pick_regime_stagflation(self):
        from quant.macro.regime_detector import _pick_regime
        regime = _pick_regime(score_inf=1, score_rate=1, real_rate=1.0, yield_inverted=False)
        assert regime == "STAGFLATION"

    def test_pick_regime_overheating(self):
        from quant.macro.regime_detector import _pick_regime
        regime = _pick_regime(score_inf=1, score_rate=1, real_rate=3.0, yield_inverted=False)
        assert regime == "OVERHEATING"

    def test_classify_no_client(self):
        from quant.macro.regime_detector import MacroRegimeDetector
        detector = MacroRegimeDetector(fred_client=None)
        snap = detector.classify()
        assert snap.regime in [
            "GOLDILOCKS", "REFLATION", "STAGFLATION", "OVERHEATING",
            "RECOVERY", "TIGHTENING", "RECESSION", "NEUTRAL_TRANSITION"
        ]


# ── EventStudyEngine ──────────────────────────────────────────────────────────
class TestEventStudyEngine:
    def _make_price_df(self, n: int = 60) -> pd.DataFrame:
        dates = pd.date_range("2024-01-02", periods=n, freq="B")
        prices = 100 + np.cumsum(np.random.randn(n) * 0.5)
        return pd.DataFrame({"Close": prices}, index=dates)

    def test_compute_daily_windows_basic(self):
        from quant.macro.event_study import EventStudyEngine
        engine = EventStudyEngine()
        df = self._make_price_df(60)
        event_dates = [df.index[20].date(), df.index[30].date(), df.index[40].date()]
        result = engine.compute_daily_windows(
            ticker="TEST",
            price_df=df,
            event_dates=event_dates,
            event_type="CPI",
        )
        assert result.ticker == "TEST"
        assert result.event_type == "CPI"
        # day_close window should have results
        wc = result.windows.get("day_close")
        assert wc is not None
        assert wc.n_obs <= 3

    def test_add_event(self):
        from quant.macro.event_study import EventStudyEngine
        engine = EventStudyEngine()
        engine.add_event(date.today(), "CPI", "BEAT", surprise_value=0.2)
        assert len(engine._event_log) == 1
        assert engine._event_log[0]["surprise_value"] == 0.2

    def test_event_window_dataclass(self):
        from quant.macro.event_study import EventWindow
        w = EventWindow(name="day_close", return_pct=1.5, n_obs=10, median_return=1.2, hit_rate=0.6)
        assert w.return_pct == 1.5
        assert w.hit_rate == 0.6


# ── StockImpactEngine ─────────────────────────────────────────────────────────
class TestStockImpactEngine:
    def _make_series(self, n: int = 300) -> pd.Series:
        dates = pd.date_range("2023-01-01", periods=n, freq="B")
        vals = 100 + np.cumsum(np.random.randn(n) * 1.0)
        return pd.Series(vals, index=dates)

    def test_set_prices_and_macro(self):
        from quant.macro.stock_impact import StockImpactEngine
        engine = StockImpactEngine()
        engine.set_prices("NVDA", self._make_series())
        engine.set_macro_factor("YIELD_10Y", self._make_series())
        assert "NVDA" in engine._price_cache
        assert "YIELD_10Y" in engine._macro_cache

    def test_compute_correlations(self):
        from quant.macro.stock_impact import StockImpactEngine
        engine = StockImpactEngine()
        engine.set_prices("NVDA", self._make_series(300))
        engine.set_macro_factor("YIELD_10Y", self._make_series(300))
        corr = engine.compute_correlations("NVDA", "YIELD_10Y")
        assert corr.ticker == "NVDA"
        assert corr.factor == "YIELD_10Y"
        assert corr.corr_252d is not None
        assert -1 <= corr.corr_252d <= 1

    def test_compute_correlations_missing_data(self):
        from quant.macro.stock_impact import StockImpactEngine
        engine = StockImpactEngine()
        # No data loaded
        corr = engine.compute_correlations("NVDA", "YIELD_10Y")
        assert corr.corr_252d is None

    def test_estimate_impact(self):
        from quant.macro.stock_impact import StockImpactEngine
        engine = StockImpactEngine()
        engine.set_prices("NVDA", self._make_series(300))
        engine.set_macro_factor("YIELD_10Y", self._make_series(300))
        est = engine.estimate_impact("NVDA", "YIELD_10Y", factor_move=0.5)
        assert est.ticker == "NVDA"
        assert isinstance(est.estimated_return, float)
        assert est.confidence in ("HIGH", "MEDIUM", "LOW")

    def test_strongest_window(self):
        from quant.macro.stock_impact import TickerMacroCorrelation
        corr = TickerMacroCorrelation(
            ticker="NVDA", factor="YIELD_10Y",
            corr_20d=0.1, corr_60d=0.5, corr_120d=0.3, corr_252d=0.2
        )
        assert corr.strongest_window() == "60d"


# ── ScenarioSimulator ─────────────────────────────────────────────────────────
class TestScenarioSimulator:
    def test_list_scenarios(self):
        from quant.macro.scenario_sim import ScenarioSimulator
        scenarios = ScenarioSimulator.list_scenarios()
        assert len(scenarios) >= 7
        names = [s["name"] for s in scenarios]
        assert "HAWKISH_SURPRISE" in names
        assert "DOVISH_PIVOT" in names
        assert "INFLATION_SHOCK" in names

    def test_run_no_engine(self):
        from quant.macro.scenario_sim import ScenarioSimulator
        sim = ScenarioSimulator(impact_engine=None)
        result = sim.run("HAWKISH_SURPRISE")
        assert result.scenario_name == "HAWKISH_SURPRISE"
        assert len(result.warnings) > 0

    def test_run_unknown_scenario(self):
        from quant.macro.scenario_sim import ScenarioSimulator
        sim = ScenarioSimulator()
        with pytest.raises(KeyError):
            sim.run("NONEXISTENT_SCENARIO")

    def test_run_custom(self):
        from quant.macro.scenario_sim import ScenarioSimulator
        sim = ScenarioSimulator(impact_engine=None)
        result = sim.run_custom(
            name="TEST_SCENARIO",
            factors={"YIELD_10Y": -0.5},
            description="Test",
        )
        assert result.scenario_name == "TEST_SCENARIO"

    def test_summary_table_empty(self):
        from quant.macro.scenario_sim import ScenarioResult
        r = ScenarioResult(
            scenario_name="TEST", description="x",
            expected_regime="GOLDILOCKS", factor_moves={}, ticker_impacts={}
        )
        df = r.summary_table()
        assert df.empty


# ── MacroDataIntegrityChecker ─────────────────────────────────────────────────
class TestMacroDataIntegrityChecker:
    def _make_daily(self, n: int = 300, val: float = 4.5) -> pd.Series:
        dates = pd.date_range("2023-01-01", periods=n, freq="B")
        return pd.Series([val] * n, index=dates)

    def test_fresh_daily_series(self):
        from quant.macro.data_integrity import MacroDataIntegrityChecker
        checker = MacroDataIntegrityChecker(as_of=date.today())
        s = self._make_daily()
        # Update last date to today
        idx = list(s.index[:-1]) + [pd.Timestamp(date.today())]
        s.index = pd.DatetimeIndex(idx)
        check = checker.check_series("GS10", s, "DAILY")
        assert check.is_fresh

    def test_stale_daily_series(self):
        from quant.macro.data_integrity import MacroDataIntegrityChecker
        checker = MacroDataIntegrityChecker(as_of=date.today())
        s = self._make_daily()
        # Last date is 300 business days ago — clearly stale
        check = checker.check_series("GS10", s, "DAILY")
        assert not check.is_fresh

    def test_outlier_detection(self):
        from quant.macro.data_integrity import MacroDataIntegrityChecker
        checker = MacroDataIntegrityChecker(as_of=date.today())
        s = self._make_daily(val=4.5)
        # Add an outlier (yield of 100% — clearly impossible)
        s.iloc[-1] = 100.0
        check = checker.check_series("GS10", s, "DAILY")
        assert check.has_outliers

    def test_empty_series(self):
        from quant.macro.data_integrity import MacroDataIntegrityChecker
        checker = MacroDataIntegrityChecker()
        check = checker.check_series("TEST", pd.Series(dtype=float), "DAILY")
        assert not check.is_fresh
        assert check.n_obs == 0

    def test_run_report(self):
        from quant.macro.data_integrity import MacroDataIntegrityChecker
        checker = MacroDataIntegrityChecker()
        report = checker.run({
            "GS10": (self._make_daily(), "DAILY"),
            "CPIAUCSL": (self._make_daily(val=315.0), "MONTHLY"),
        })
        assert report.total_series == 2


# ── BEAClient ─────────────────────────────────────────────────────────────────
class TestBEAClient:
    def test_no_key_returns_empty(self):
        from quant.macro.bea_client import BEAClient
        client = BEAClient(api_key=None)
        result = client.get_pce_history("PCE_TOTAL")
        assert isinstance(result, pd.Series)
        assert result.empty

    @patch("quant.macro.bea_client.requests.get")
    def test_parse_pce_response(self, mock_get):
        from quant.macro.bea_client import BEAClient
        mock_resp = MagicMock()
        mock_resp.raise_for_status = lambda: None
        mock_resp.json.return_value = {
            "BEAAPI": {
                "Results": {
                    "Data": [
                        {"LineNumber": "1", "TimePeriod": "2026M09", "DataValue": "120.5"},
                        {"LineNumber": "1", "TimePeriod": "2026M10", "DataValue": "121.0"},
                        {"LineNumber": "2", "TimePeriod": "2026M09", "DataValue": "118.0"},
                    ]
                }
            }
        }
        mock_get.return_value = mock_resp
        client = BEAClient(api_key="test_key")
        s = client.get_pce_history("PCE_TOTAL")
        assert isinstance(s, pd.Series)
        assert len(s) == 2  # only LineNumber "1" rows


# ── Point-in-Time contract ────────────────────────────────────────────────────
def test_macro_release_uses_initial_release_flag():
    """MacroRelease.is_initial_release must default to True."""
    from quant.macro.inflation_engine import MacroRelease
    r = MacroRelease(
        indicator="CPI_MOM",
        release_date=date(2026, 11, 13),
        reference_period="Oct 2026",
        actual=0.2,
        consensus=0.2,
        previous=0.3,
    )
    assert r.is_initial_release is True


def test_surprise_is_actual_minus_consensus_not_previous():
    """Core requirement: Surprise = Actual - Consensus, never Actual - Previous."""
    from quant.macro.inflation_engine import MacroRelease
    r = MacroRelease(
        indicator="CPI_MOM",
        release_date=date(2026, 11, 13),
        reference_period="Oct 2026",
        actual=0.3,
        consensus=0.2,
        previous=0.4,
    )
    assert r.surprise == pytest.approx(0.1)       # actual - consensus
    assert r.surprise_vs_prev == pytest.approx(-0.1)  # actual - previous (secondary only)
    # The classification uses surprise (actual-consensus), not surprise_vs_prev
    assert r.classification == "IN_LINE"           # 0.1/0.1 = 1σ exactly (boundary → IN_LINE)
