"""
Section 9 — Buy&Sell Integration (Read Only)
Tests for QTMReader and QTMResult.

IS_PAPER=True  READ_ONLY=True
All tests use in-memory dicts or a tmp_path fixture — no live disk files required
(unless testing the real qtm_results dir, which is covered by test_reads_real_files).
"""
from __future__ import annotations

import json
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from quant.integration.reader import (
    VALID_RESULT_TYPES,
    QTMReader,
    QTMResult,
)

# ── helpers ──────────────────────────────────────────────────────────────────

GOOD_ENVELOPE: dict = {
    "schema_version": "1.0",
    "result_type": "montecarlo",
    "symbol": "NVDA",
    "source": "quant-time-machine",
    "as_of": "2026-01-01T00:00:00+00:00",
    "ttl_seconds": 86400,
    "seed": 42,
    "is_decision_input": False,
    "disclaimer": "simulation reference only",
    "result": {"paths": 10000, "probability_of_gain": 0.6},
}


def _make_reader(envelopes: dict[str, dict]) -> tuple[QTMReader, Path]:
    """Write envelopes into a tmp dir and return a reader pointed at it."""
    tmp = Path(tempfile.mkdtemp())
    for result_type, data in envelopes.items():
        path = tmp / f"{result_type}_latest.json"
        path.write_text(json.dumps(data), encoding="utf-8")
    return QTMReader(results_dir=tmp), tmp


# ── QTMResult dataclass ───────────────────────────────────────────────────────


class TestQTMResult:
    def test_instantiation(self):
        r = QTMResult(
            schema_version="1.0",
            result_type="montecarlo",
            symbol="NVDA",
            source="quant-time-machine",
            as_of=datetime(2026, 1, 1, tzinfo=timezone.utc),
            ttl_seconds=86400,
            seed=42,
            is_decision_input=False,
            disclaimer="sim only",
        )
        assert r.result_type == "montecarlo"
        assert r.is_decision_input is False

    def test_result_defaults_empty_dict(self):
        r = QTMResult(
            schema_version="1.0",
            result_type="regime",
            symbol="AAPL",
            source="quant-time-machine",
            as_of=datetime(2026, 1, 1, tzinfo=timezone.utc),
            ttl_seconds=3600,
            seed=None,
            is_decision_input=False,
            disclaimer="sim",
        )
        assert r.result == {}

    def test_seed_can_be_none(self):
        r = QTMResult(
            schema_version="1.0",
            result_type="regime",
            symbol="X",
            source="quant-time-machine",
            as_of=datetime(2026, 1, 1, tzinfo=timezone.utc),
            ttl_seconds=3600,
            seed=None,
            is_decision_input=False,
            disclaimer="d",
        )
        assert r.seed is None


# ── VALID_RESULT_TYPES ────────────────────────────────────────────────────────


class TestValidResultTypes:
    def test_contains_all_seven(self):
        expected = {
            "montecarlo", "backtest", "regime", "risk",
            "smart_money", "strategy_validation", "technical_analysis",
        }
        assert expected == VALID_RESULT_TYPES

    def test_is_frozenset(self):
        assert isinstance(VALID_RESULT_TYPES, frozenset)


# ── validate_envelope ─────────────────────────────────────────────────────────


class TestValidateEnvelope:
    def _reader(self):
        return QTMReader(results_dir=Path("/nonexistent"))

    def test_valid_envelope_passes(self):
        self._reader().validate_envelope(dict(GOOD_ENVELOPE))

    def test_missing_required_field_raises(self):
        bad = dict(GOOD_ENVELOPE)
        del bad["is_decision_input"]
        with pytest.raises(ValueError, match="Missing required field"):
            self._reader().validate_envelope(bad)

    def test_is_decision_input_true_raises(self):
        bad = dict(GOOD_ENVELOPE, is_decision_input=True)
        with pytest.raises(ValueError, match="is_decision_input must be false"):
            self._reader().validate_envelope(bad)

    def test_is_decision_input_string_raises(self):
        bad = dict(GOOD_ENVELOPE, is_decision_input="false")
        with pytest.raises(ValueError, match="is_decision_input must be false"):
            self._reader().validate_envelope(bad)

    def test_wrong_source_raises(self):
        bad = dict(GOOD_ENVELOPE, source="other-tool")
        with pytest.raises(ValueError, match="source must be"):
            self._reader().validate_envelope(bad)

    def test_unknown_result_type_raises(self):
        bad = dict(GOOD_ENVELOPE, result_type="unknown_type")
        with pytest.raises(ValueError, match="result_type"):
            self._reader().validate_envelope(bad)

    def test_negative_ttl_raises(self):
        bad = dict(GOOD_ENVELOPE, ttl_seconds=-1)
        with pytest.raises(ValueError, match="ttl_seconds"):
            self._reader().validate_envelope(bad)

    def test_zero_ttl_raises(self):
        bad = dict(GOOD_ENVELOPE, ttl_seconds=0)
        with pytest.raises(ValueError, match="ttl_seconds"):
            self._reader().validate_envelope(bad)

    def test_result_not_dict_raises(self):
        bad = dict(GOOD_ENVELOPE, result=[1, 2, 3])
        with pytest.raises(ValueError, match="result must be a JSON object"):
            self._reader().validate_envelope(bad)

    def test_all_result_types_accepted(self):
        reader = self._reader()
        for rt in VALID_RESULT_TYPES:
            env = dict(GOOD_ENVELOPE, result_type=rt)
            reader.validate_envelope(env)  # must not raise


# ── is_fresh ─────────────────────────────────────────────────────────────────


class TestIsFresh:
    def _result(self, as_of: datetime, ttl: int = 3600) -> QTMResult:
        return QTMResult(
            schema_version="1.0",
            result_type="regime",
            symbol="X",
            source="quant-time-machine",
            as_of=as_of,
            ttl_seconds=ttl,
            seed=None,
            is_decision_input=False,
            disclaimer="d",
        )

    def test_fresh_within_ttl(self):
        now = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
        r = self._result(as_of=now - timedelta(seconds=1800), ttl=3600)
        assert QTMReader().is_fresh(r, now=now) is True

    def test_stale_beyond_ttl(self):
        now = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
        r = self._result(as_of=now - timedelta(seconds=7200), ttl=3600)
        assert QTMReader().is_fresh(r, now=now) is False

    def test_exactly_at_ttl_is_fresh(self):
        now = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
        r = self._result(as_of=now - timedelta(seconds=3600), ttl=3600)
        assert QTMReader().is_fresh(r, now=now) is True

    def test_naive_as_of_treated_as_utc(self):
        now = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
        naive = datetime(2026, 1, 1, 11, 30, 0)  # 30 min ago, naive
        r = self._result(as_of=naive, ttl=3600)
        assert QTMReader().is_fresh(r, now=now) is True


# ── read ──────────────────────────────────────────────────────────────────────


class TestRead:
    def test_read_returns_qtm_result(self):
        reader, _ = _make_reader({"montecarlo": GOOD_ENVELOPE})
        result = reader.read("montecarlo")
        assert isinstance(result, QTMResult)

    def test_read_correct_result_type(self):
        reader, _ = _make_reader({"montecarlo": GOOD_ENVELOPE})
        assert reader.read("montecarlo").result_type == "montecarlo"

    def test_read_is_decision_input_always_false(self):
        reader, _ = _make_reader({"montecarlo": GOOD_ENVELOPE})
        result = reader.read("montecarlo")
        assert result.is_decision_input is False

    def test_read_symbol_preserved(self):
        reader, _ = _make_reader({"montecarlo": GOOD_ENVELOPE})
        assert reader.read("montecarlo").symbol == "NVDA"

    def test_read_result_dict_preserved(self):
        reader, _ = _make_reader({"montecarlo": GOOD_ENVELOPE})
        r = reader.read("montecarlo")
        assert r.result["probability_of_gain"] == 0.6

    def test_read_unknown_type_raises_value_error(self):
        reader = QTMReader(results_dir=Path("/nonexistent"))
        with pytest.raises(ValueError, match="Unknown result_type"):
            reader.read("not_a_type")

    def test_read_missing_file_raises_file_not_found(self):
        tmp = Path(tempfile.mkdtemp())
        reader = QTMReader(results_dir=tmp)
        with pytest.raises(FileNotFoundError):
            reader.read("montecarlo")

    def test_read_bad_envelope_raises_value_error(self):
        bad = dict(GOOD_ENVELOPE, is_decision_input=True)
        reader, _ = _make_reader({"montecarlo": bad})
        with pytest.raises(ValueError):
            reader.read("montecarlo")

    def test_read_as_of_parsed_to_datetime(self):
        reader, _ = _make_reader({"montecarlo": GOOD_ENVELOPE})
        r = reader.read("montecarlo")
        assert isinstance(r.as_of, datetime)

    def test_read_all_seven_types(self):
        envelopes = {rt: dict(GOOD_ENVELOPE, result_type=rt) for rt in VALID_RESULT_TYPES}
        reader, _ = _make_reader(envelopes)
        results = reader.read_all()
        assert len(results) == 7

    def test_read_all_skips_missing_files(self):
        # Only montecarlo present
        reader, _ = _make_reader({"montecarlo": GOOD_ENVELOPE})
        results = reader.read_all()
        assert len(results) == 1
        assert results[0].result_type == "montecarlo"

    def test_read_seed_none_allowed(self):
        env = dict(GOOD_ENVELOPE)
        env.pop("seed", None)  # seed is optional
        reader, _ = _make_reader({"montecarlo": env})
        r = reader.read("montecarlo")
        assert r.seed is None


# ── integration with real qtm_results dir ────────────────────────────────────


class TestRealResultFiles:
    """Read the real qtm_results files if they exist — no fabrication."""

    _REAL_DIR = (
        Path(__file__).resolve().parents[1] / "qtm_results"
    )

    def _skip_if_missing(self, result_type: str):
        path = self._REAL_DIR / f"{result_type}_latest.json"
        if not path.exists():
            pytest.skip(f"Real file not found: {path}")

    def test_real_montecarlo_valid(self):
        self._skip_if_missing("montecarlo")
        r = QTMReader(self._REAL_DIR).read("montecarlo")
        assert r.is_decision_input is False
        assert r.result_type == "montecarlo"

    def test_real_backtest_valid(self):
        self._skip_if_missing("backtest")
        r = QTMReader(self._REAL_DIR).read("backtest")
        assert r.is_decision_input is False

    def test_real_regime_valid(self):
        self._skip_if_missing("regime")
        r = QTMReader(self._REAL_DIR).read("regime")
        assert r.is_decision_input is False

    def test_real_risk_valid(self):
        self._skip_if_missing("risk")
        r = QTMReader(self._REAL_DIR).read("risk")
        assert r.is_decision_input is False

    def test_real_smart_money_valid(self):
        self._skip_if_missing("smart_money")
        r = QTMReader(self._REAL_DIR).read("smart_money")
        assert r.is_decision_input is False

    def test_real_strategy_validation_valid(self):
        self._skip_if_missing("strategy_validation")
        r = QTMReader(self._REAL_DIR).read("strategy_validation")
        assert r.is_decision_input is False

    def test_real_technical_analysis_valid(self):
        self._skip_if_missing("technical_analysis")
        r = QTMReader(self._REAL_DIR).read("technical_analysis")
        assert r.is_decision_input is False

    def test_read_all_real_returns_list(self):
        if not self._REAL_DIR.exists():
            pytest.skip("qtm_results dir not found")
        results = QTMReader(self._REAL_DIR).read_all()
        assert isinstance(results, list)
        for r in results:
            assert r.is_decision_input is False
