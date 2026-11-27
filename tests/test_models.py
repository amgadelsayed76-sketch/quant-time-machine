"""Phase 1 tests — Pydantic data models."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from quant.models.bar import Bar, BarSeries, Timeframe
from quant.models.trade import Trade, TradeDirection, TradeResult
from quant.models.position import Position, PositionPart
from quant.models.simulation import SimConfig, SimResult
from quant.models.level import Level, LevelKind, OrderBlock, FairValueGap


# ── Bar ──────────────────────────────────────────────────────────────────────

def _bar(**kwargs):
    defaults = dict(
        symbol="AAPL", timeframe=Timeframe.D1,
        timestamp=datetime(2024, 1, 2, tzinfo=timezone.utc),
        open=180.0, high=185.0, low=178.0, close=183.0, volume=5_000_000,
    )
    defaults.update(kwargs)
    return Bar(**defaults)


def test_bar_valid():
    b = _bar()
    assert b.symbol == "AAPL"
    assert b.close == 183.0


def test_bar_high_lt_low_raises():
    with pytest.raises(Exception):
        _bar(high=170.0, low=178.0)


def test_bar_negative_volume_raises():
    with pytest.raises(Exception):
        _bar(volume=-1)


def test_bar_series_sorted():
    b1 = _bar(timestamp=datetime(2024, 1, 3, tzinfo=timezone.utc))
    b2 = _bar(timestamp=datetime(2024, 1, 2, tzinfo=timezone.utc))
    series = BarSeries(symbol="AAPL", timeframe=Timeframe.D1, bars=[b1, b2])
    assert series.bars[0].timestamp < series.bars[1].timestamp


def test_bar_series_to_dataframe():
    bars = [_bar(timestamp=datetime(2024, 1, i + 1, tzinfo=timezone.utc)) for i in range(5)]
    series = BarSeries(symbol="AAPL", timeframe=Timeframe.D1, bars=bars)
    df = series.to_dataframe()
    assert len(df) == 5
    assert "close" in df.columns


# ── Trade ─────────────────────────────────────────────────────────────────────

def _trade(**kwargs):
    defaults = dict(
        id="T001", symbol="AAPL", direction=TradeDirection.LONG,
        entry_time=datetime(2024, 1, 2, tzinfo=timezone.utc),
        entry_price=180.0, stop_price=170.0, target_price=210.0, shares=10.0,
    )
    defaults.update(kwargs)
    return Trade(**defaults)


def test_trade_reward_risk():
    t = _trade()
    assert t.reward_risk == pytest.approx(3.0)


def test_trade_pnl_winner():
    t = _trade(exit_price=210.0, result=TradeResult.TARGET)
    assert t.pnl == pytest.approx(300.0)
    assert t.is_winner is True


def test_trade_pnl_loser():
    t = _trade(exit_price=170.0, result=TradeResult.STOP)
    assert t.pnl == pytest.approx(-100.0)
    assert t.is_winner is False


def test_trade_pnl_r():
    t = _trade(exit_price=210.0, result=TradeResult.TARGET)
    assert t.pnl_r == pytest.approx(3.0)


# ── Position ──────────────────────────────────────────────────────────────────

def _position():
    part1 = PositionPart(
        part=1, entry_time=datetime(2024, 1, 2, tzinfo=timezone.utc),
        entry_price=180.0, shares=5.0, stop_price=165.0, target_price=225.0,
    )
    return Position(symbol="AAPL", parts=[part1], current_price=190.0)


def test_position_avg_cost():
    p = _position()
    assert p.avg_cost == pytest.approx(180.0)


def test_position_unrealized_pnl():
    p = _position()
    assert p.unrealized_pnl == pytest.approx(50.0)


def test_position_next_part_price():
    p = _position()
    assert p.next_part_price == pytest.approx(144.0)


def test_position_parts_filled():
    p = _position()
    assert p.parts_filled == 1


# ── SimConfig ─────────────────────────────────────────────────────────────────

def test_sim_config_enforces_min_paths():
    cfg = SimConfig(symbol="AAPL", entry_price=180, stop_price=165, target_price=225, n_paths=100)
    assert cfg.n_paths == 10_000


def test_sim_config_reward_risk():
    cfg = SimConfig(symbol="AAPL", entry_price=180, stop_price=165, target_price=225, n_paths=10_000)
    assert cfg.reward_risk == pytest.approx(3.0)


# ── Level models ──────────────────────────────────────────────────────────────

def test_level_confidence_strong():
    lv = Level(price=180.0, kind=LevelKind.SUPPORT, touches=5, hold_rate=0.80)
    assert lv.confidence >= 70


def test_order_block_midpoint():
    ob = OrderBlock(bar_index=10, direction="bullish", top=185.0, bottom=175.0)
    assert ob.midpoint == pytest.approx(180.0)


def test_fvg_size_pct():
    fvg = FairValueGap(bar_index=20, direction="bullish", top=183.0, bottom=180.0)
    assert fvg.size_pct == pytest.approx(3.0 / 180.0)
