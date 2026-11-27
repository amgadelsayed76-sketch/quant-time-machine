"""Tests for Section 18: Statistical Guards & Permission Hardening.

Covers:
  - QTM-012: run_backtest() emits UserWarning when n_trades < 30
  - QTM-012: warning is NOT emitted when n_trades >= 30
  - QTM-012: BacktestResult.metrics["significant"] is False when < 30 trades
  - QTM-012: MIN_TRADES_FOR_SIGNIFICANCE is 30 in both engine and metrics modules
  - QTM-023: .claude/settings.json no longer allows Bash(python*) or Bash(pip*)
  - QTM-023: .claude/settings.json allows the specific safe patterns

IS_PAPER=True  READ_ONLY=True
RC5 — Section 18  |  No orders placed, no broker actions taken.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

IS_PAPER = True
READ_ONLY = True

REPO_ROOT = Path(__file__).parent.parent


# ── QTM-012: minimum-trade statistical guard ──────────────────────────────────

from quant.backtesting.engine import BacktestConfig, run_backtest, MIN_TRADES_FOR_SIGNIFICANCE
from quant.backtesting.metrics import MIN_TRADES_FOR_SIGNIFICANCE as METRICS_MIN


def _make_price_df(n: int, seed: int = 42) -> pd.DataFrame:
    """n bars of synthetic OHLCV — deterministic, no NaN, High >= Low."""
    rng = np.random.default_rng(seed)
    close = 100.0 + np.cumsum(rng.normal(0, 0.5, n))
    close = np.clip(close, 10, None)
    half_spread = np.abs(rng.normal(0.1, 0.05, n))
    return pd.DataFrame({
        "open":   close * (1 + rng.uniform(-0.002, 0.002, n)),
        "high":   close + half_spread,
        "low":    close - half_spread,
        "close":  close,
        "volume": rng.integers(100_000, 1_000_000, n).astype(float),
    }, index=pd.date_range("2022-01-03", periods=n, freq="B"))


def _signals_always_buy(df: pd.DataFrame, stop_pct: float = 0.03,
                         target_rr: float = 2.0) -> pd.DataFrame:
    """Entry=True on every bar, stop 3% below close, target at 2R."""
    return pd.DataFrame({
        "entry":     True,
        "stop":      df["close"] * (1 - stop_pct),
        "target":    df["close"] * (1 + stop_pct * target_rr),
        "target_rr": np.nan,
    }, index=df.index)


def test_min_trades_constant_is_30():
    assert MIN_TRADES_FOR_SIGNIFICANCE == 30


def test_metrics_constant_matches_engine():
    """Both modules must share the same threshold."""
    assert MIN_TRADES_FOR_SIGNIFICANCE == METRICS_MIN


def test_warning_emitted_when_too_few_trades():
    """run_backtest() warns UserWarning when result has < 30 trades."""
    # 10 bars → at most a handful of trades; well below 30
    df = _make_price_df(10)
    cfg = BacktestConfig(
        commission_per_trade=1.0,
        slippage_pct=0.001,
        entry_parts=1,
        allow_frictionless=False,
    )
    sigs = _signals_always_buy(df)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = run_backtest(df, sigs, cfg)
    qtm_warnings = [w for w in caught if issubclass(w.category, UserWarning)
                    and "QTM-012" in str(w.message)]
    assert len(qtm_warnings) >= 1, (
        "run_backtest() must emit a QTM-012 UserWarning when n_trades < 30"
    )
    assert result.metrics["significant"] is False


def test_warning_not_emitted_when_enough_trades():
    """No UserWarning when the backtest produces >= 30 trades.

    Uses a tight stop (0.3% from entry) so each trade closes quickly and the
    3,000-bar window reliably produces 30+ individual trades.
    """
    df = _make_price_df(3000)
    cfg = BacktestConfig(
        commission_per_trade=1.0,
        slippage_pct=0.001,
        entry_parts=1,
        allow_frictionless=False,
    )
    # Tight stop so trades close fast → high trade count
    sigs = _signals_always_buy(df, stop_pct=0.003, target_rr=2.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = run_backtest(df, sigs, cfg)
    n = result.metrics["n_trades"]
    assert n >= 30, f"Test precondition failed: expected >= 30 trades, got {n}"
    qtm_warnings = [w for w in caught if issubclass(w.category, UserWarning)
                    and "QTM-012" in str(w.message)]
    assert len(qtm_warnings) == 0, (
        f"run_backtest() must NOT warn when n_trades={n} >= 30"
    )
    assert result.metrics["significant"] is True


def test_significant_flag_false_when_zero_trades():
    """Zero-trade backtest: metrics['significant'] is False."""
    df = _make_price_df(50)
    cfg = BacktestConfig(
        commission_per_trade=1.0,
        slippage_pct=0.001,
        entry_parts=1,
        allow_frictionless=False,
    )
    # Signals that never fire (entry=False everywhere)
    sigs = pd.DataFrame({
        "entry":     False,
        "stop":      df["close"] * 0.97,
        "target":    df["close"] * 1.06,
        "target_rr": np.nan,
    }, index=df.index)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        result = run_backtest(df, sigs, cfg)
    assert result.metrics["significant"] is False


def test_warning_message_contains_trade_count():
    """The warning text must state the actual trade count."""
    df = _make_price_df(8)
    cfg = BacktestConfig(
        commission_per_trade=1.0,
        slippage_pct=0.001,
        entry_parts=1,
        allow_frictionless=False,
    )
    sigs = _signals_always_buy(df)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = run_backtest(df, sigs, cfg)
    n = result.metrics["n_trades"]
    qtm_warnings = [w for w in caught if "QTM-012" in str(w.message)]
    assert any(str(n) in str(w.message) for w in qtm_warnings), (
        "QTM-012 warning must include the actual trade count"
    )


# ── QTM-023: .claude/settings.json permission hardening ──────────────────────

def _load_settings() -> dict:
    settings_path = REPO_ROOT / ".claude" / "settings.json"
    assert settings_path.exists(), ".claude/settings.json does not exist"
    return json.loads(settings_path.read_text(encoding="utf-8"))


def _allowed_patterns() -> list[str]:
    settings = _load_settings()
    return settings.get("permissions", {}).get("allow", [])


def test_settings_no_bare_python_star():
    """Bash(python*) must not appear — it allows arbitrary Python execution."""
    patterns = _allowed_patterns()
    assert "Bash(python*)" not in patterns, (
        "QTM-023: 'Bash(python*)' is overly broad and must be replaced with specific patterns"
    )


def test_settings_no_pip_star():
    """Bash(pip*) must not appear — it allows arbitrary package installation."""
    patterns = _allowed_patterns()
    assert "Bash(pip*)" not in patterns, (
        "QTM-023: 'Bash(pip*)' allows arbitrary package installs and must be removed"
    )


def test_settings_allows_pytest():
    """pytest* must still be allowed so test runs don't require approval."""
    patterns = _allowed_patterns()
    assert any("pytest" in p for p in patterns), (
        ".claude/settings.json must allow pytest* for automated test execution"
    )


def test_settings_allows_ruff():
    """ruff* must still be allowed for linting."""
    patterns = _allowed_patterns()
    assert any("ruff" in p for p in patterns), (
        ".claude/settings.json must allow ruff* for linting"
    )


def test_settings_allows_python_module_invocation():
    """At least one specific python -m * pattern must remain to run project modules."""
    patterns = _allowed_patterns()
    assert any("python" in p and "-m" in p for p in patterns), (
        ".claude/settings.json must allow at least one specific 'python -m …' pattern"
    )
