"""The five fixed rules, checked on the installed trader-timemachine skill (patched 2026-11-14).

Skipped when the skill is not installed on this machine.
"""
from __future__ import annotations

import importlib.util
import random
from pathlib import Path

import pytest

SKILL = Path.home() / ".claude" / "skills" / "trader-timemachine" / "timemachine.py"
pytestmark = pytest.mark.skipif(not SKILL.exists(), reason="trader-timemachine skill not installed")


@pytest.fixture(scope="module")
def tm():
    spec = importlib.util.spec_from_file_location("timemachine_skill", SKILL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _pool(tm, shape):
    """Every slot offers the same (open, high, low, close) bar, relative to the previous close."""
    return [[shape] * 5 for _ in range(tm.SESSION_BARS)]


def _run(tm, shape, **kw):
    args = dict(entry=100.0, stop=95.0, target=110.0, k=8, last=20, replays=500, seed=19, window=0)
    args.update(kw)
    return tm.simulate(_pool(tm, shape), args.pop("entry"), args.pop("stop"), args.pop("target"),
                       args.pop("k"), args.pop("last"), **args)


class TestRules:
    def test_both_touched_in_one_bar_counts_as_stop(self, tm):
        r = _run(tm, (1.0, 1.20, 0.90, 1.0))
        assert r["p_stop"] == 1.0 and r["p_target"] == 0.0

    def test_target_only_bar_wins_and_target_fill_has_no_slippage(self, tm):
        r = _run(tm, (1.0, 1.12, 0.99, 1.0), slippage_pct=0.0)
        assert r["p_target"] == 1.0 and r["avg_R"] == pytest.approx(2.0)
        costly = _run(tm, (1.0, 1.12, 0.99, 1.0), slippage_pct=0.10)
        # only the entry fill is slipped (target is a limit): 100 -> 100.10, so R = (110 - 100.10) / 5
        assert costly["avg_R_net"] == pytest.approx((110 - 100.10) / 5, abs=1e-3)

    def test_gap_through_the_stop_fills_at_the_open(self, tm):
        r = _run(tm, (0.90, 0.91, 0.88, 0.89), slippage_pct=0.0)
        assert r["p_stop"] == 1.0
        assert r["avg_R"] == -1.0                                   # the gross figure is the legacy -1R
        assert r["avg_R_net"] == pytest.approx((90 - 100) / 5)      # but the real fill is the open: -2R

    def test_slippage_hurts_stops_and_closes_too(self, tm):
        stop_run = _run(tm, (1.0, 1.01, 0.94, 1.0), slippage_pct=0.10)
        # entry 100.10, stop 95 filled at 94.905 -> (94.905 - 100.10) / 5
        assert stop_run["avg_R_net"] == pytest.approx((95 * 0.999 - 100.10) / 5, abs=1e-3)
        flat = _run(tm, (1.0, 1.01, 0.995, 1.0), slippage_pct=0.10)
        assert flat["p_neither"] == 1.0
        assert flat["avg_R_net"] == pytest.approx((100 * 0.999 - 100.10) / 5, abs=1e-3)

    def test_commission_only_counts_with_a_share_count(self, tm):
        base = _run(tm, (1.0, 1.12, 0.99, 1.0), slippage_pct=0.0)
        no_shares = _run(tm, (1.0, 1.12, 0.99, 1.0), slippage_pct=0.0, commission=1.0)
        with_shares = _run(tm, (1.0, 1.12, 0.99, 1.0), slippage_pct=0.0, commission=1.0, shares=10)
        assert no_shares["avg_R_net"] == base["avg_R_net"] and not no_shares["costs"]["commission_included"]
        assert with_shares["costs"]["commission_included"]
        assert with_shares["avg_R_net"] == pytest.approx(base["avg_R_net"] - (2 * 1.0 / 10) / 5)

    def test_seed_reproduces_and_changes_the_result(self, tm):
        rng = random.Random(0)
        pool = [[(1.0, 1 + rng.random() * 0.02, 1 - rng.random() * 0.02, 1 + rng.uniform(-.01, .01))
                 for _ in range(60)] for _ in range(tm.SESSION_BARS)]
        a = tm.simulate(pool, 100, 98, 103, 8, 40, 800, 19, 2, "buy")
        b = tm.simulate(pool, 100, 98, 103, 8, 40, 800, 19, 2, "buy")
        c = tm.simulate(pool, 100, 98, 103, 8, 40, 800, 7, 2, "buy")
        assert a["seed"] == 19 and a["p_target"] == b["p_target"] and a["avg_R_net"] == b["avg_R_net"]
        assert (a["p_target"], a["p_stop"]) != (c["p_target"], c["p_stop"])


class TestIntervals:
    def test_wilson(self, tm):
        lo, hi = tm.wilson(500, 1000)
        assert lo < 0.5 < hi and hi - lo == pytest.approx(0.062, abs=0.002)
        assert tm.wilson(0, 0) == [0.0, 1.0]
        assert tm.wilson(0, 10000)[0] == 0.0

    def test_result_carries_intervals_that_contain_the_estimate(self, tm):
        rng = random.Random(1)
        pool = [[(1.0, 1 + rng.random() * 0.01, 1 - rng.random() * 0.01, 1 + rng.uniform(-.006, .006))
                 for _ in range(60)] for _ in range(tm.SESSION_BARS)]
        r = tm.simulate(pool, 100, 99, 101, 8, 40, 2000, 19, 2, "buy")
        for key, estimate in (("p_target", r["p_target"]), ("p_stop", r["p_stop"]), ("p_neither", r["p_neither"])):
            lo, hi = r["ci95"][key]
            assert lo <= estimate <= hi

    def test_history_uncertainty_is_wider_for_fewer_sessions(self, tm):
        def sessions(n, seed):
            rng = random.Random(seed)
            out = []
            for d in range(n):
                price, bars = 100.0, []
                for _ in range(tm.SESSION_BARS):
                    o = price
                    c = o * (1 + rng.gauss(0, 0.002))
                    bars.append({"o": o, "h": max(o, c) * 1.0005, "l": min(o, c) * 0.9995, "c": c})
                    price = c
                out.append(("2026-01-%02d" % (d % 28 + 1), bars))
            return out

        def width(n):
            u = tm.history_uncertainty(sessions(n, 3), 100, 99.5, 100.6, 8, 60, resamples=12, replays=600)
            return u["p_target"][2] - u["p_target"][0], u

        few, u_few = width(25)
        many, _ = width(120)
        assert u_few["sessions"] == 25 and u_few["resamples"] == 12
        assert u_few["p_target"][0] <= u_few["p_target"][1] <= u_few["p_target"][2]
        assert few > many

    def test_uncertainty_runs_are_deterministic(self, tm):
        rng = random.Random(2)
        sess = [("d%d" % i, [{"o": 100, "h": 100.2, "l": 99.8, "c": 100 + rng.uniform(-.1, .1)}
                             for _ in range(tm.SESSION_BARS)]) for i in range(30)]
        a = tm.history_uncertainty(sess, 100, 99.6, 100.8, 8, 40, resamples=6, replays=300)
        b = tm.history_uncertainty(sess, 100, 99.6, 100.8, 8, 40, resamples=6, replays=300)
        assert a == b

    def test_net_r_helper_matches_hand_calculation(self, tm):
        # long, entry 100, stop 95 -> risk 5; target limit: no slippage on exit
        assert tm.net_R("target", True, 100, 110, 5, 0.001, 0) == pytest.approx((110 - 100.1) / 5)
        assert tm.net_R("stop", True, 100, 95, 5, 0.001, 0) == pytest.approx((95 * 0.999 - 100.1) / 5)
        # short mirrors it
        assert tm.net_R("target", False, 100, 90, 5, 0.001, 0) == pytest.approx((99.9 - 90) / 5)
        assert tm.net_R("stop", False, 100, 105, 5, 0.001, 0.2) == pytest.approx((99.9 - 105 * 1.001 - 0.2) / 5)
