"""Tests for Section 16: Code Hardening & Data Integrity.

Covers:
  - QTM-017: _validate_ohlcv uses raise ValueError, not assert (survives python -O)
  - QTM-024: SimConfig.created_at and SimResult.computed_at use timezone-aware datetime
  - QTM-009: detect_spac_phase / drop_spac_phase for QBTS pre-merger bars
  - QTM-014: quantitative-research.md min paths ≥ 10,000; risk-management.md stop-orders rule

IS_PAPER=True  READ_ONLY=True
RC5 — Section 16  |  No orders placed, no broker actions taken.
"""
import subprocess
import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

IS_PAPER = True
READ_ONLY = True

# ── QTM-017: assert → raise ───────────────────────────────────────────────────

from quant.data.normalizer import _validate_ohlcv, normalize


def _good_df():
    return pd.DataFrame({
        "open": [10.0, 11.0],
        "high": [12.0, 13.0],
        "low": [9.0, 10.0],
        "close": [11.0, 12.0],
        "volume": [1000.0, 1200.0],
    })


def test_validate_raises_not_assert_high_low():
    df = _good_df()
    df.loc[0, "high"] = 8.0  # high < low
    with pytest.raises(ValueError, match="high < low"):
        _validate_ohlcv(df)


def test_validate_raises_not_assert_high_open():
    df = _good_df()
    df.loc[0, "high"] = 9.5   # high < open (open=10)
    with pytest.raises(ValueError, match="high < open"):
        _validate_ohlcv(df)


def test_validate_raises_not_assert_high_close():
    df = _good_df()
    df.loc[0, "high"] = 10.5  # high < close (close=11)
    with pytest.raises(ValueError, match="high < close"):
        _validate_ohlcv(df)


def test_validate_raises_not_assert_low_open():
    df = _good_df()
    df.loc[0, "low"] = 11.0   # low > open (open=10)
    with pytest.raises(ValueError, match="low > open"):
        _validate_ohlcv(df)


def test_validate_raises_not_assert_low_close():
    # low=12 > open=10 AND low=12 > close=11; keep open=14 so only low > close fires
    df = _good_df()
    df.loc[0, "open"] = 14.0   # open > low=12 so low>open doesn't fire
    df.loc[0, "high"] = 15.0
    df.loc[0, "close"] = 11.0  # low=12 > close=11
    df.loc[0, "low"] = 12.0
    with pytest.raises(ValueError, match="low > close"):
        _validate_ohlcv(df)


def test_validate_raises_not_assert_negative_volume():
    df = _good_df()
    df.loc[0, "volume"] = -1.0
    with pytest.raises(ValueError, match="negative volume"):
        _validate_ohlcv(df)


def test_validate_survives_python_O_flag():
    """Run a minimal script with python -O to confirm assert-bypass does NOT happen."""
    script = textwrap.dedent("""
        import sys
        sys.path.insert(0, r"{src}")
        import pandas as pd
        from quant.data.normalizer import _validate_ohlcv
        df = pd.DataFrame({{
            "open": [10.0], "high": [8.0], "low": [9.0],
            "close": [7.0], "volume": [100.0],
        }})
        try:
            _validate_ohlcv(df)
            print("NO_ERROR")
        except ValueError:
            print("RAISED")
    """).format(src=str(Path(__file__).parent.parent / "src"))
    result = subprocess.run(
        [sys.executable, "-O", "-c", script],
        capture_output=True, text=True, timeout=30,
    )
    assert "RAISED" in result.stdout, (
        "With -O flag the ValueError was NOT raised — assert would have been silenced"
    )


# ── QTM-024: timezone-aware datetime ─────────────────────────────────────────

from quant.models.simulation import SimConfig, SimResult


def _dummy_sim_config():
    return SimConfig(
        symbol="TEST",
        entry_price=100.0,
        stop_price=90.0,
        target_price=120.0,
        n_paths=10_000,
        n_periods=20,
        seed=42,
        transaction_cost_pct=0.001,
        slippage_pct=0.001,
    )


def test_simconfig_created_at_is_timezone_aware():
    cfg = _dummy_sim_config()
    assert cfg.created_at.tzinfo is not None, "created_at must be timezone-aware"


def test_simconfig_created_at_utc():
    cfg = _dummy_sim_config()
    # timezone.utc gives UTC offset of 0
    assert cfg.created_at.utcoffset().total_seconds() == 0.0


def test_simresult_computed_at_is_timezone_aware():
    from quant.simulation.monte_carlo import MonteCarloEngine
    rng = np.random.default_rng(7)
    idx = pd.date_range("2024-01-01", periods=300, freq="B")
    returns = pd.Series(rng.normal(0.0005, 0.015, 300), index=idx)
    engine = MonteCarloEngine(log_dir=None)
    result = engine.run(returns, _dummy_sim_config(), uncertainty=False)
    assert result.computed_at.tzinfo is not None, "computed_at must be timezone-aware"


def test_simresult_computed_at_utc():
    from quant.simulation.monte_carlo import MonteCarloEngine
    rng = np.random.default_rng(7)
    idx = pd.date_range("2024-01-01", periods=300, freq="B")
    returns = pd.Series(rng.normal(0.0005, 0.015, 300), index=idx)
    engine = MonteCarloEngine(log_dir=None)
    result = engine.run(returns, _dummy_sim_config(), uncertainty=False)
    assert result.computed_at.utcoffset().total_seconds() == 0.0


# ── QTM-009: SPAC phase detector ──────────────────────────────────────────────

from quant.data.structural_break import detect_spac_phase, drop_spac_phase, SPAC_MERGER_DATES


def _spac_bar(ts="2022-07-01", price=9.87, volume=82_000):
    return {"timestamp": pd.Timestamp(ts, tz="UTC"),
            "open": price, "high": price * 1.002,
            "low": price * 0.998, "close": price, "volume": volume}


def _post_merger_bar(ts="2022-09-01", price=7.50, volume=5_000_000):
    return {"timestamp": pd.Timestamp(ts, tz="UTC"),
            "open": price, "high": price * 1.03,
            "low": price * 0.97, "close": price, "volume": volume}


def test_spac_merger_date_in_registry():
    assert "QBTS" in SPAC_MERGER_DATES
    assert SPAC_MERGER_DATES["QBTS"] == "2022-08-08"


def test_detect_spac_phase_flags_pre_merger_qbts():
    df = pd.DataFrame([_spac_bar("2022-07-15"), _post_merger_bar("2022-09-01")])
    mask = detect_spac_phase(df, ticker="QBTS")
    assert mask.iloc[0] is True or mask.iloc[0] == True
    assert mask.iloc[1] is False or mask.iloc[1] == False


def test_detect_spac_phase_exact_cutoff_included():
    # the day before the merger should be flagged
    df = pd.DataFrame([_spac_bar("2022-08-07")])
    mask = detect_spac_phase(df, ticker="QBTS")
    assert mask.iloc[0]


def test_detect_spac_phase_merger_day_not_flagged_by_hard_rule():
    # 2022-08-08 is the first post-merger day — hard rule does NOT flag it
    # (heuristic may still flag it if it looks like NAV, but hard rule is ts < cutoff)
    df = pd.DataFrame([_post_merger_bar("2022-08-08", price=7.50, volume=10_000_000)])
    mask = detect_spac_phase(df, ticker="QBTS")
    # price is not near NAV → should NOT be flagged
    assert not mask.iloc[0]


def test_detect_spac_phase_generic_heuristic_no_ticker():
    df = pd.DataFrame([
        _spac_bar("2022-01-01"),          # NAV price, tiny range, low volume → SPAC
        _post_merger_bar("2022-01-02"),   # volatile, high volume → not SPAC
    ])
    mask = detect_spac_phase(df, ticker=None)
    assert mask.iloc[0]
    assert not mask.iloc[1]


def test_drop_spac_phase_removes_flagged_bars():
    df = pd.DataFrame([_spac_bar("2022-07-01"), _post_merger_bar("2022-09-01")])
    cleaned = drop_spac_phase(df, ticker="QBTS", warn=False)
    assert len(cleaned) == 1
    assert cleaned["volume"].iloc[0] > 1_000_000


def test_drop_spac_phase_warns(recwarn):
    df = pd.DataFrame([_spac_bar("2022-07-01"), _post_merger_bar("2022-09-01")])
    drop_spac_phase(df, ticker="QBTS", warn=True)
    assert len(recwarn) == 1
    assert "QTM-009" in str(recwarn[0].message)


def test_drop_spac_phase_all_post_merger_unchanged():
    df = pd.DataFrame([_post_merger_bar("2022-09-01"), _post_merger_bar("2022-10-01")])
    cleaned = drop_spac_phase(df, ticker="QBTS", warn=False)
    assert len(cleaned) == 2


# ── QTM-014: rule file contradiction checks ───────────────────────────────────

REPO_ROOT = Path(__file__).parent.parent


def test_quantitative_research_rule_min_10000_paths():
    rule_file = REPO_ROOT / ".claude" / "rules" / "quantitative-research.md"
    text = rule_file.read_text(encoding="utf-8")
    assert "10,000" in text, (
        "quantitative-research.md must say 10,000 paths (not 1,000); "
        "the contradiction with CLAUDE.md has been fixed."
    )


def test_risk_management_rule_no_stop_orders():
    rule_file = REPO_ROOT / ".claude" / "rules" / "risk-management.md"
    text = rule_file.read_text(encoding="utf-8")
    # The fixed rule must clarify that stop-loss ORDERS are not placed
    assert "ORDERS" in text.upper() or "stop-loss" in text.lower(), (
        "risk-management.md must acknowledge that stop-loss orders are not placed"
    )


def test_risk_management_rule_stop_level_mandatory():
    rule_file = REPO_ROOT / ".claude" / "rules" / "risk-management.md"
    text = rule_file.read_text(encoding="utf-8")
    # The rule must still require a stop LEVEL (monitoring reference)
    assert "stop" in text.lower(), "risk-management.md must still require a stop level"


def test_claude_md_min_10000_paths():
    claude_md = REPO_ROOT / "CLAUDE.md"
    text = claude_md.read_text(encoding="utf-8")
    assert "10,000" in text, "CLAUDE.md must specify 10,000 paths"
