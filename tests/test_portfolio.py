"""Phase 7 tests — portfolio tracker, exposure and monitoring."""
from __future__ import annotations

from datetime import datetime

import pytest

from quant.models.position import Position, PositionPart
from quant.portfolio import (
    PortfolioMonitor, PortfolioTracker, check_limits, exposure_table, group_exposure,
)

AED = 1 / 3.6725
SECTORS = {"AAA": "Tech", "BBB": "Tech", "CCC": "Energy"}


def _position(symbol, fills, price, stop, target, market="US", currency="USD") -> Position:
    """fills: list of (entry_price, shares), one per filled part."""
    parts = [PositionPart(part=k + 1, entry_time=datetime(2024, 1, 2 + k),
                          entry_price=p, shares=s, stop_price=stop, target_price=target)
             for k, (p, s) in enumerate(fills)]
    return Position(symbol=symbol, parts=parts, current_price=price,
                    market=market, currency=currency)


def _tracker() -> PortfolioTracker:
    """Three positions and enough cash to make equity exactly $100,000."""
    positions = [
        _position("AAA", [(100, 50)], price=110, stop=95, target=130),
        _position("BBB", [(50, 100)], price=46, stop=45, target=65),
        _position("CCC", [(2.5, 10_000)], price=2.6, stop=2.0, target=3.5,
                  market="UAE", currency="AED"),
    ]
    invested = 5_500 + 4_600 + 26_000 * AED
    return PortfolioTracker(positions, cash=100_000 - invested)


# ── Tracker ───────────────────────────────────────────────────────────────────

class TestTracker:
    def test_valuation_in_usd(self):
        t = _tracker()
        assert t.equity == pytest.approx(100_000)
        assert t.value_usd(t.get("CCC")) == pytest.approx(26_000 * AED)
        assert t.positions_value == pytest.approx(5_500 + 4_600 + 26_000 * AED)
        assert t.unrealized_pnl == pytest.approx(500 - 400 + 1_000 * AED)

    def test_open_risk(self):
        t = _tracker()
        assert t.risk_usd(t.get("AAA")) == pytest.approx(15 * 50)
        assert t.open_risk == pytest.approx(750 + 100 + 6_000 * AED)

    def test_risk_is_zero_below_stop(self):
        t = PortfolioTracker([_position("X", [(100, 10)], price=90, stop=95, target=130)])
        assert t.open_risk == 0.0

    def test_multi_part_average_cost(self):
        p = _position("X", [(100, 10), (80, 10), (64, 10)], price=70, stop=50, target=150)
        t = PortfolioTracker([p], cash=0)
        row = t.to_dataframe().iloc[0]
        assert row["parts_filled"] == 3
        assert row["avg_cost"] == pytest.approx(244 / 3)
        assert row["shares"] == 30
        assert row["weight_pct"] == pytest.approx(100.0)

    def test_dataframe_columns(self):
        frame = _tracker().to_dataframe()
        assert list(frame["symbol"]) == ["AAA", "BBB", "CCC"]
        assert frame["weight_pct"].sum() == pytest.approx(
            (5_500 + 4_600 + 26_000 * AED) / 1_000)
        assert frame.loc[1, "pnl_pct"] == pytest.approx(-8.0)

    def test_update_prices_reports_stale_symbols(self):
        t = _tracker()
        stale = t.update_prices({"AAA": 120.0, "CCC": 2.7})
        assert stale == ["BBB"]
        assert t.get("AAA").current_price == 120.0
        assert t.get("BBB").current_price == 46

    def test_unknown_currency_rejected(self):
        with pytest.raises(ValueError, match="no FX rate"):
            PortfolioTracker([_position("X", [(1, 1)], 1, 0.5, 2, currency="EUR")])

    def test_csv_round_trip(self, tmp_path):
        original = PortfolioTracker(
            [_position("X", [(100, 10), (80, 10)], price=85, stop=50, target=150),
             _position("CCC", [(2.5, 1000)], 2.6, 2.0, 3.5, market="UAE", currency="AED")],
            cash=1_000)
        path = tmp_path / "positions.csv"
        original.to_csv(path)
        loaded = PortfolioTracker.from_csv(path, prices={"X": 85, "CCC": 2.6}, cash=1_000)
        assert loaded.equity == pytest.approx(original.equity)
        assert loaded.get("X").parts_filled == 2
        assert loaded.get("X").avg_cost == pytest.approx(90)
        assert loaded.get("CCC").currency == "AED"

    def test_csv_requires_a_price_for_every_symbol(self, tmp_path):
        path = tmp_path / "positions.csv"
        _tracker().to_csv(path)
        with pytest.raises(ValueError, match=r"no current price supplied for \['BBB', 'CCC'\]"):
            PortfolioTracker.from_csv(path, prices={"AAA": 110})


# ── Exposure ──────────────────────────────────────────────────────────────────

class TestExposure:
    def test_table_sorted_by_weight(self):
        table = exposure_table(_tracker(), SECTORS)
        assert list(table["symbol"]) == ["CCC", "AAA", "BBB"]
        assert table.loc[1, "weight_pct"] == pytest.approx(5.5)
        assert list(table["sector"]) == ["Energy", "Tech", "Tech"]

    def test_unmapped_symbol_is_unknown(self):
        table = exposure_table(_tracker(), {"AAA": "Tech"})
        assert set(table["sector"]) == {"Tech", "Unknown"}

    def test_group_exposure(self):
        t = _tracker()
        by_sector = group_exposure(t, "sector", SECTORS)
        assert by_sector.loc["Tech", "weight_pct"] == pytest.approx(10.1)
        by_currency = group_exposure(t, "currency")
        assert by_currency.loc["AED", "value_usd"] == pytest.approx(26_000 * AED)
        assert group_exposure(t, "market").loc["US", "weight_pct"] == pytest.approx(10.1)
        with pytest.raises(ValueError):
            group_exposure(t, "country")

    def test_no_breaches_within_limits(self):
        assert check_limits(_tracker(), SECTORS) == []

    def test_position_and_sector_breaches(self):
        t = PortfolioTracker([
            _position("AAA", [(100, 130)], price=100, stop=90, target=130),
            _position("BBB", [(100, 130)], price=100, stop=90, target=130),
            _position("CCC", [(100, 50)], price=100, stop=90, target=130),
        ], cash=69_000)
        breaches = check_limits(t, SECTORS)
        assert [(b["kind"], b["name"]) for b in breaches] == [
            ("position", "AAA"), ("position", "BBB"), ("sector", "Tech")]
        assert breaches[2]["weight_pct"] == pytest.approx(26.0)

    def test_unknown_sector_not_counted_as_a_sector(self):
        t = PortfolioTracker([
            _position("Q1", [(100, 90)], 100, 90, 130),
            _position("Q2", [(100, 90)], 100, 90, 130),
            _position("Q3", [(100, 90)], 100, 90, 130),
        ], cash=73_000)
        assert check_limits(t, {}) == []

    def test_empty_portfolio(self):
        t = PortfolioTracker([], cash=10_000)
        assert exposure_table(t).empty
        assert check_limits(t) == []
        assert t.to_dataframe().empty


# ── Monitor ───────────────────────────────────────────────────────────────────

def _kinds(alerts):
    return [(a.kind, a.symbol) for a in alerts]


class TestMonitor:
    monitor = PortfolioMonitor()

    def _single(self, price, stop=90.0, target=130.0, fills=((100, 10),)):
        return PortfolioTracker(
            [_position("X", list(fills), price=price, stop=stop, target=target)], cash=99_000)

    def test_quiet_portfolio(self):
        assert self.monitor.check(self._single(price=105)) == []

    def test_stop_near_and_hit(self):
        assert _kinds(self.monitor.check(self._single(price=92))) == [("stop_near", "X")]
        hit = self.monitor.check(self._single(price=90))
        assert _kinds(hit) == [("stop_hit", "X")] and hit[0].level == "critical"
        assert _kinds(self.monitor.check(self._single(price=93))) == []

    def test_target_near_and_hit(self):
        assert _kinds(self.monitor.check(self._single(price=127))) == [("target_near", "X")]
        assert _kinds(self.monitor.check(self._single(price=131))) == [("target_hit", "X")]

    def test_scale_in_level(self):
        tracker = self._single(price=79, stop=50)
        alerts = self.monitor.check(tracker)
        assert _kinds(alerts) == [("scale_in", "X")]
        assert "part 2 level 80.00" in alerts[0].message

    def test_scale_in_uses_last_filled_part(self):
        fills = ((100, 10), (80, 10))
        assert self.monitor.check(self._single(price=70, stop=50, fills=fills)) == []
        alerts = self.monitor.check(self._single(price=63, stop=50, fills=fills))
        assert "part 3 level 64.00" in alerts[0].message

    def test_no_scale_in_when_level_is_below_stop(self):
        kinds = _kinds(self.monitor.check(self._single(price=79, stop=85)))
        assert ("scale_in", "X") not in kinds

    def test_no_scale_in_when_all_parts_filled(self):
        fills = ((100, 10), (80, 10), (64, 10))
        assert self.monitor.check(self._single(price=40, stop=30, fills=fills)) == []

    def test_drawdown_alerts(self):
        tracker = self._single(price=105)
        half = self.monitor.check(tracker, drawdown=0.12)
        assert _kinds(half) == [("drawdown_half_size", None)]
        halt = self.monitor.check(tracker, drawdown=0.25)
        assert _kinds(halt) == [("drawdown_halt", None)] and halt[0].level == "critical"

    def test_limit_alerts_and_severity_order(self):
        t = PortfolioTracker([
            _position("AAA", [(100, 130)], price=91, stop=90, target=130),
            _position("BBB", [(100, 130)], price=100, stop=90, target=101),
        ], cash=75_000)
        alerts = self.monitor.check(t, SECTORS, drawdown=0.25)
        levels = [a.level for a in alerts]
        assert levels == sorted(levels, key=["critical", "warning", "info"].index)
        kinds = _kinds(alerts)
        assert kinds[0] == ("drawdown_halt", None)
        assert ("stop_near", "AAA") in kinds
        assert ("position_limit", "AAA") in kinds and ("position_limit", "BBB") in kinds
        assert ("target_near", "BBB") in kinds

    def test_mixed_portfolio(self):
        alerts = self.monitor.check(_tracker(), SECTORS)
        assert _kinds(alerts) == [("stop_near", "BBB")]

    def test_snapshot(self):
        snap = self.monitor.snapshot(_tracker(), SECTORS, drawdown=0.05)
        assert snap["equity"] == pytest.approx(100_000)
        assert snap["open_risk_pct"] == pytest.approx((850 + 6_000 * AED) / 1_000)
        assert len(snap["positions"]) == 3
        assert snap["by_sector"].loc["Tech", "weight_pct"] == pytest.approx(10.1)
        assert snap["alert_counts"] == {"critical": 0, "warning": 1, "info": 0}
        assert snap["drawdown"] == 0.05
