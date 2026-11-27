"""Phase 7 tests — risk management engine."""
from __future__ import annotations

import pandas as pd
import pytest

from quant.risk import RiskEngine, RiskLimits, fixed_risk, three_part_plan
from quant.risk import drawdown as dd
from quant.risk.position_sizing import half_kelly, kelly_fraction


# ── Position sizing ───────────────────────────────────────────────────────────

class TestPositionSizing:
    def test_fixed_risk(self):
        # 1% of 100k = $1000 risk over $20 per share
        assert fixed_risk(100_000, 100, 80) == pytest.approx(50)

    def test_fixed_risk_capped_by_position_limit(self):
        # Risk sizing wants 200 shares ($20k) but the 10% cap allows $10k
        assert fixed_risk(100_000, 100, 95) == pytest.approx(100)

    @pytest.mark.parametrize("entry,stop", [(100, 100), (100, 105), (0, -5)])
    def test_fixed_risk_invalid(self, entry, stop):
        with pytest.raises(ValueError):
            fixed_risk(100_000, entry, stop)

    def test_three_part_plan_wide_stop(self):
        plan = three_part_plan(100_000, entry=100, stop=50, target=250)
        assert [p.part for p in plan.parts] == [1, 2, 3]
        assert [p.price for p in plan.parts] == pytest.approx([100, 80, 64])
        assert plan.part_shares == pytest.approx(20 / 3)
        assert plan.total_shares == pytest.approx(20)
        assert plan.risk_dollars == pytest.approx(20 / 3 * (50 + 30 + 14))
        assert plan.risk_dollars <= 1000          # never more than 1% of equity
        assert plan.reward_risk == pytest.approx(3.0)
        assert plan.first_part_cost == pytest.approx(100 * 20 / 3)

    def test_three_part_plan_tight_stop_keeps_first_part_only(self):
        plan = three_part_plan(100_000, entry=100, stop=95, target=110)
        assert len(plan.parts) == 1
        assert plan.total_shares == pytest.approx(100 / 3)
        assert plan.risk_dollars == pytest.approx(100 / 3 * 5)

    def test_three_part_plan_part_exactly_at_stop_is_dropped(self):
        plan = three_part_plan(100_000, entry=100, stop=80, target=150)
        assert len(plan.parts) == 1

    def test_three_part_plan_needs_target_above_entry(self):
        with pytest.raises(ValueError, match="target"):
            three_part_plan(100_000, entry=100, stop=90, target=100)

    def test_kelly(self):
        assert kelly_fraction(0.6, avg_win=2, avg_loss=1) == pytest.approx(0.4)
        assert half_kelly(0.6, 2, 1) == pytest.approx(0.2)
        assert kelly_fraction(0.3, 1, 1) == 0.0       # negative edge -> no bet
        assert kelly_fraction(0.6, 2, 0) == 0.0


# ── Drawdown ──────────────────────────────────────────────────────────────────

class TestDrawdown:
    EQUITY = pd.Series([100.0, 120, 90, 96, 130, 117],
                       index=pd.date_range("2024-01-01", periods=6, freq="B"))

    def test_levels(self):
        assert dd.max_drawdown(self.EQUITY) == pytest.approx(-0.25)
        assert dd.current_drawdown(self.EQUITY) == pytest.approx(-0.10)

    def test_circuit_breakers(self):
        assert dd.should_half_size(self.EQUITY)
        assert not dd.should_halt(self.EQUITY)
        assert dd.should_halt(self.EQUITY, halt_threshold=0.10)
        assert not dd.should_half_size(pd.Series([100.0, 110, 120]))

    def test_underwater_periods(self):
        periods = dd.underwater_periods(self.EQUITY)
        assert len(periods) == 2
        first, second = periods.iloc[0], periods.iloc[1]
        assert first["start"] == self.EQUITY.index[2]
        assert first["end"] == self.EQUITY.index[4]
        assert first["depth"] == pytest.approx(-0.25)
        assert first["bars"] == 2
        assert pd.isna(second["end"]) and second["bars"] == 1

    def test_no_drawdown(self):
        assert dd.underwater_periods(pd.Series([1.0, 2, 3])).empty


# ── Risk engine ───────────────────────────────────────────────────────────────

class TestRiskEngine:
    engine = RiskEngine()

    def test_limits_match_project_config(self):
        limits = RiskLimits.from_yaml()
        assert limits == RiskLimits()
        assert RiskLimits.from_yaml(min_reward_risk=3.0).min_reward_risk == 3.0

    def test_approves_valid_trade(self):
        d = self.engine.evaluate_trade(entry=100, stop=80, target=150, equity=100_000)
        assert d.approved and d.reasons == []
        assert d.reward_risk == pytest.approx(2.5)
        assert d.size_multiplier == 1.0
        assert d.plan.total_shares == pytest.approx(50 / 3)     # only part 1 is above the stop
        assert any("1 of 3 parts" in w for w in d.warnings)

    def test_full_three_parts_no_warnings(self):
        d = self.engine.evaluate_trade(entry=100, stop=50, target=250, equity=100_000)
        assert d.approved and d.warnings == []
        assert len(d.plan.parts) == 3

    @pytest.mark.parametrize("stop", [None, 0, 100, 110])
    def test_stop_is_mandatory(self, stop):
        d = self.engine.evaluate_trade(entry=100, stop=stop, target=150, equity=100_000)
        assert not d.approved and d.plan is None
        assert any("stop" in r for r in d.reasons)

    def test_rejects_low_reward_risk(self):
        d = self.engine.evaluate_trade(entry=100, stop=90, target=115, equity=100_000)
        assert not d.approved
        assert any("reward:risk 1.50" in r for r in d.reasons)

    def test_reward_risk_exactly_at_minimum_passes(self):
        assert self.engine.evaluate_trade(100, 95, 110, 100_000).approved

    def test_drawdown_halt(self):
        d = self.engine.evaluate_trade(100, 80, 150, 100_000, drawdown=0.20)
        assert not d.approved
        assert any("halt" in r for r in d.reasons)

    def test_drawdown_half_size(self):
        normal = self.engine.evaluate_trade(100, 80, 150, 100_000)
        halved = self.engine.evaluate_trade(100, 80, 150, 100_000, drawdown=0.12)
        assert halved.approved and halved.size_multiplier == 0.5
        assert halved.plan.part_shares == pytest.approx(normal.plan.part_shares / 2)
        assert any("halved" in w for w in halved.warnings)

    def test_single_position_cap(self):
        d = self.engine.evaluate_trade(100, 95, 110, 100_000)
        assert d.plan.part_shares * 3 == pytest.approx(100)      # $10k, not the $20k risk sizing
        assert any("single-position" in w for w in d.warnings)

    def test_existing_holding_reduces_room(self):
        d = self.engine.evaluate_trade(100, 95, 110, 100_000, symbol_exposure=6_000)
        assert d.plan.part_shares * 3 == pytest.approx(40)

    def test_position_already_at_limit(self):
        d = self.engine.evaluate_trade(100, 95, 110, 100_000, symbol_exposure=10_000)
        assert not d.approved
        assert any("single-position" in r for r in d.reasons)

    def test_sector_cap(self):
        d = self.engine.evaluate_trade(100, 95, 110, 100_000, sector_exposure=22_000)
        assert d.approved
        assert d.plan.part_shares * 3 == pytest.approx(30)
        assert any("sector" in w for w in d.warnings)

    def test_sector_full(self):
        d = self.engine.evaluate_trade(100, 95, 110, 100_000, sector_exposure=25_000)
        assert not d.approved
        assert any("sector" in r for r in d.reasons)

    def test_all_failures_are_reported_together(self):
        d = self.engine.evaluate_trade(100, 90, 110, 100_000, drawdown=0.3,
                                       symbol_exposure=20_000)
        assert len(d.reasons) == 3

    def test_planned_loss_never_exceeds_risk_budget(self):
        for stop in (50, 60, 70, 79, 81, 90, 97, 99.5):
            d = self.engine.evaluate_trade(100, stop, 100 + 3 * (100 - stop), 100_000)
            assert d.approved
            assert d.plan.risk_dollars <= 1000 + 1e-6
            assert d.plan.total_shares * 100 <= 10_000 + 1e-6
