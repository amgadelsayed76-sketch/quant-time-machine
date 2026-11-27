"""Phase 4 tests — Smart Money Engine + no-lookahead validation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _frame(open_, high, low, close, volume=None) -> pd.DataFrame:
    n = len(close)
    return pd.DataFrame({
        "open": open_, "high": high, "low": low, "close": close,
        "volume": np.full(n, 1_000_000.0) if volume is None else volume,
    }, index=pd.date_range("2022-01-03", periods=n, freq="B"))


def _ohlcv(n: int = 300, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = np.clip(100 + rng.normal(0, 1, n).cumsum(), 10, None)
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) + abs(rng.normal(0, 0.5, n))
    low = np.minimum(open_, close) - abs(rng.normal(0, 0.5, n))
    volume = rng.integers(1_000_000, 5_000_000, n).astype(float)
    return _frame(open_, high, low, close, volume)


def _from_pivots(bars: list[int], prices: list[float]) -> pd.DataFrame:
    """Piecewise-linear closes through the given pivots; open = previous close."""
    close = np.interp(np.arange(bars[-1] + 1), bars, prices)
    open_ = np.concatenate([[close[0]], close[:-1]])
    return _frame(open_, np.maximum(open_, close) + 0.5,
                  np.minimum(open_, close) - 0.5, close)


def _zigzag() -> pd.DataFrame:
    """Uptrend with higher highs / higher lows, then a sharp reversal."""
    return _from_pivots([0, 8, 16, 24, 32, 40, 52],
                        [100, 110, 105, 120, 112, 130, 95])


def _fvg_frame(retrace_low: float | None = None) -> pd.DataFrame:
    """Bullish gap between bar 4's high (101) and bar 6's low (103)."""
    n = 12
    close = np.array([100.0] * 5 + [106.0] + [107.0] * 6)
    open_ = np.array([100.0] * 6 + [106.0] + [107.0] * 5)
    high = np.maximum(open_, close) + 1.0
    low = np.minimum(open_, close) - 1.0
    low[6] = 103.0
    if retrace_low is not None:
        low[9] = retrace_low
    assert n == len(close)
    return _frame(open_, high, low, close)


# ── Swing points ──────────────────────────────────────────────────────────────

class TestSwingPoints:
    def test_shape(self):
        from quant.smart_money.bos_choch import swing_points
        df = _ohlcv()
        result = swing_points(df["high"], df["low"])
        assert list(result.columns) == ["swing_high", "swing_low"]
        assert len(result) == len(df)

    def test_peak_and_trough_located(self):
        from quant.smart_money.bos_choch import swing_points
        df = _from_pivots([0, 10, 20, 30], [100, 110, 95, 105])
        result = swing_points(df["high"], df["low"], lookback=3)
        assert result["swing_high"].iloc[10] == pytest.approx(110.5)
        assert result["swing_low"].iloc[20] == pytest.approx(94.5)

    def test_confirmed_level_is_delayed_by_lookback(self):
        from quant.smart_money.bos_choch import confirmed_swing_levels
        df = _from_pivots([0, 10, 20, 30], [100, 110, 95, 105])
        levels = confirmed_swing_levels(df["high"], df["low"], lookback=3)
        assert levels["last_swing_high"].iloc[:13].isna().all()
        assert levels["last_swing_high"].iloc[13] == pytest.approx(110.5)


# ── BOS / CHoCH ───────────────────────────────────────────────────────────────

class TestBosChoch:
    def test_columns_and_length(self):
        from quant.smart_money.bos_choch import detect
        df = _ohlcv()
        result = detect(df)
        assert set(result.columns) == {"bos_bull", "bos_bear", "choch_bull", "choch_bear"}
        assert len(result) == len(df)
        assert all(result[c].dtype == bool for c in result.columns)

    def test_at_most_one_event_per_bar(self):
        from quant.smart_money.bos_choch import detect
        assert (detect(_ohlcv()).sum(axis=1) <= 1).all()

    def test_uptrend_gives_bullish_bos(self):
        from quant.smart_money.bos_choch import detect
        result = detect(_zigzag(), lookback=3)
        assert result["bos_bull"].sum() == 2
        assert not result["bos_bear"].any()
        assert not result["choch_bull"].any()

    def test_reversal_gives_bearish_choch(self):
        from quant.smart_money.bos_choch import detect
        result = detect(_zigzag(), lookback=3)
        assert result["choch_bear"].sum() == 1
        last_bos = np.flatnonzero(result["bos_bull"].to_numpy())[-1]
        choch = np.flatnonzero(result["choch_bear"].to_numpy())[0]
        assert choch > last_bos

    def test_trend_flips_after_choch(self):
        from quant.smart_money.bos_choch import market_structure
        structure = market_structure(_zigzag(), lookback=3)
        assert structure["trend"].iloc[30] == 1
        assert structure["trend"].iloc[-1] == -1

    def test_break_bar_closes_beyond_level(self):
        from quant.smart_money.bos_choch import confirmed_swing_levels, detect
        df = _ohlcv()
        sig = detect(df)
        levels = confirmed_swing_levels(df["high"], df["low"])
        bull = sig["bos_bull"] | sig["choch_bull"]
        bear = sig["bos_bear"] | sig["choch_bear"]
        assert bull.any() and bear.any()
        assert (df["close"][bull] > levels["last_swing_high"][bull]).all()
        assert (df["close"][bear] < levels["last_swing_low"][bear]).all()


# ── Order blocks ──────────────────────────────────────────────────────────────

class TestOrderBlocks:
    def test_bullish_ob_is_last_down_candle_before_break(self):
        from quant.smart_money.order_blocks import find_order_blocks
        df = _zigzag()
        blocks = find_order_blocks(df, lookback=3, include_mitigated=True)
        first = [b for b in blocks if b.direction == "bullish"][0]
        assert first.index == 16
        assert df["close"].iloc[16] < df["open"].iloc[16]
        assert first.break_index > first.index
        assert first.top == pytest.approx(df["high"].iloc[16])
        assert first.bottom == pytest.approx(df["low"].iloc[16])

    def test_bearish_ob_from_reversal(self):
        from quant.smart_money.order_blocks import find_order_blocks
        df = _zigzag()
        blocks = find_order_blocks(df, lookback=3, include_mitigated=True)
        bearish = [b for b in blocks if b.direction == "bearish"]
        assert len(bearish) == 1
        assert df["close"].iloc[bearish[0].index] > df["open"].iloc[bearish[0].index]

    def test_default_returns_only_unmitigated(self):
        from quant.smart_money.order_blocks import find_order_blocks
        df = _ohlcv()
        every = find_order_blocks(df, include_mitigated=True)
        fresh = find_order_blocks(df)
        assert every
        assert all(not b.mitigated for b in fresh)
        assert len(fresh) == sum(not b.mitigated for b in every)

    def test_mitigation_means_price_returned_to_zone(self):
        from quant.smart_money.order_blocks import find_order_blocks
        df = _ohlcv()
        for b in find_order_blocks(df, include_mitigated=True):
            after = df.iloc[b.break_index + 1:]
            if b.direction == "bullish":
                assert b.mitigated == bool((after["low"] <= b.top).any())
            else:
                assert b.mitigated == bool((after["high"] >= b.bottom).any())

    def test_geometry_and_strength(self):
        from quant.smart_money.order_blocks import find_order_blocks
        for b in find_order_blocks(_ohlcv(), include_mitigated=True):
            assert b.top >= b.bottom
            assert 0.0 <= b.strength <= 1.0

    def test_no_duplicate_blocks(self):
        from quant.smart_money.order_blocks import find_order_blocks
        blocks = find_order_blocks(_ohlcv(), include_mitigated=True)
        keys = [(b.index, b.direction) for b in blocks]
        assert len(keys) == len(set(keys))


# ── Fair value gaps ───────────────────────────────────────────────────────────

class TestFairValueGaps:
    def test_bullish_gap_detected(self):
        from quant.smart_money.fvg import find_fvgs
        gaps = find_fvgs(_fvg_frame())
        assert len(gaps) == 1
        gap = gaps[0]
        assert (gap.direction, gap.index, gap.confirmed_index) == ("bullish", 5, 6)
        assert gap.bottom == pytest.approx(101.0)
        assert gap.top == pytest.approx(103.0)
        assert gap.size == pytest.approx(2.0)
        assert gap.filled_pct == 0.0

    def test_bearish_gap_detected(self):
        from quant.smart_money.fvg import find_fvgs
        df = _fvg_frame()
        mirrored = _frame(200 - df["open"], 200 - df["low"], 200 - df["high"],
                          200 - df["close"])
        gaps = find_fvgs(mirrored)
        assert len(gaps) == 1
        assert gaps[0].direction == "bearish"
        assert gaps[0].bottom == pytest.approx(97.0)
        assert gaps[0].top == pytest.approx(99.0)

    def test_partial_fill_tracked(self):
        from quant.smart_money.fvg import find_fvgs
        gaps = find_fvgs(_fvg_frame(retrace_low=102.5))
        assert len(gaps) == 1
        assert gaps[0].filled_pct == pytest.approx(0.25)
        assert not gaps[0].mitigated

    def test_deep_fill_mitigates(self):
        from quant.smart_money.fvg import find_fvgs
        df = _fvg_frame(retrace_low=101.5)
        assert find_fvgs(df) == []
        gap = find_fvgs(df, include_mitigated=True)[0]
        assert gap.filled_pct == pytest.approx(0.75)
        assert gap.mitigated

    def test_full_fill_capped_at_one(self):
        from quant.smart_money.fvg import find_fvgs
        gap = find_fvgs(_fvg_frame(retrace_low=99.0), include_mitigated=True)[0]
        assert gap.filled_pct == 1.0

    def test_min_size_filter(self):
        from quant.smart_money.fvg import find_fvgs
        assert find_fvgs(_fvg_frame(), min_size_pct=0.05) == []

    def test_random_data_invariants(self):
        from quant.smart_money.fvg import find_fvgs
        gaps = find_fvgs(_ohlcv(), include_mitigated=True)
        assert gaps
        for g in gaps:
            assert g.top > g.bottom
            assert 0.0 <= g.filled_pct <= 1.0


# ── Liquidity ─────────────────────────────────────────────────────────────────

def _equal_highs(extra: tuple[list[int], list[float]] = ([], [])) -> pd.DataFrame:
    return _from_pivots([0, 8, 16, 24, 34] + extra[0],
                        [100, 105, 100, 105.1, 98] + extra[1])


def _sweep_frame() -> pd.DataFrame:
    """Single swing high of 105 at bar 10, wicked through at bar 30."""
    n = 45
    i = np.arange(n)
    close = np.where(i <= 10, 99.5 + 0.05 * i, 100.0 - 0.05 * (i - 10))
    high = close + 0.5
    low = close - 0.5
    high[10] = 105.0
    high[30] = 106.0
    return _frame(close.copy(), high, low, close)


class TestLiquidity:
    def test_equal_highs_form_buy_side_pool(self):
        from quant.smart_money.liquidity import find_liquidity_pools
        pools = find_liquidity_pools(_equal_highs(), lookback=3)
        buy = [p for p in pools if p.direction == "buy_side"]
        assert len(buy) == 1
        assert buy[0].strength == 2
        assert buy[0].price == pytest.approx(105.55, abs=0.1)
        assert not buy[0].swept

    def test_equal_lows_form_sell_side_pool(self):
        from quant.smart_money.liquidity import find_liquidity_pools
        df = _equal_highs()
        mirrored = _frame(200 - df["open"], 200 - df["low"], 200 - df["high"],
                          200 - df["close"])
        pools = find_liquidity_pools(mirrored, lookback=3)
        assert [p.direction for p in pools] == ["sell_side"]

    def test_swept_pool_is_dropped(self):
        from quant.smart_money.liquidity import find_liquidity_pools
        df = _equal_highs(([44], [110.0]))
        assert not [p for p in find_liquidity_pools(df, lookback=3)
                    if p.direction == "buy_side"]
        swept = [p for p in find_liquidity_pools(df, lookback=3, include_swept=True)
                 if p.direction == "buy_side"]
        assert len(swept) == 1 and swept[0].swept

    def test_far_apart_highs_do_not_cluster(self):
        from quant.smart_money.liquidity import find_liquidity_pools
        df = _from_pivots([0, 8, 16, 24, 34], [100, 105, 100, 108, 98])
        assert not [p for p in find_liquidity_pools(df, lookback=3)
                    if p.direction == "buy_side"]

    def test_pools_sorted_by_distance(self):
        from quant.smart_money.liquidity import find_liquidity_pools
        df = _ohlcv()
        current = df["close"].iloc[-1]
        dist = [abs(p.price - current)
                for p in find_liquidity_pools(df, tolerance_pct=0.005, include_swept=True)]
        assert dist and dist == sorted(dist)

    def test_sweep_above_detected(self):
        from quant.smart_money.liquidity import find_liquidity_sweeps
        sweeps = find_liquidity_sweeps(_sweep_frame())
        assert len(sweeps) == 1
        s = sweeps[0]
        assert (s.index, s.direction) == (30, "above")
        assert s.level == pytest.approx(105.0)
        assert s.close < s.level

    def test_close_beyond_level_is_not_a_sweep(self):
        from quant.smart_money.liquidity import find_liquidity_sweeps
        df = _sweep_frame()
        df.iloc[30, df.columns.get_loc("close")] = 105.5
        assert find_liquidity_sweeps(df) == []

    def test_sweep_signals_match_list(self):
        from quant.smart_money.liquidity import find_liquidity_sweeps, sweep_signals
        df = _ohlcv()
        signals = sweep_signals(df)
        sweeps = find_liquidity_sweeps(df)
        assert sweeps
        assert len(sweeps) == int(signals["sweep_above"].sum() + signals["sweep_below"].sum())


# ── Engine ────────────────────────────────────────────────────────────────────

class TestSmartMoneyEngine:
    def test_result_columns(self):
        from quant.smart_money.engine import SIGNAL_COLUMNS, SmartMoneyEngine
        df = _ohlcv()
        result = SmartMoneyEngine().compute(df)
        assert len(result.df) == len(df)
        for col in SIGNAL_COLUMNS:
            assert col in result.df.columns

    def test_input_not_mutated(self):
        from quant.smart_money.engine import SmartMoneyEngine
        df = _ohlcv()
        before = df.copy()
        SmartMoneyEngine().compute(df)
        pd.testing.assert_frame_equal(df, before)

    def test_premium_discount_zones(self):
        from quant.smart_money.engine import SmartMoneyEngine
        out = SmartMoneyEngine().compute(_ohlcv()).df
        known = out["equilibrium"].notna()
        assert ((out["premium_zone"] + out["discount_zone"]) <= 1).all()
        assert (out.loc[known & (out["premium_zone"] == 1), "close"]
                > out.loc[known & (out["premium_zone"] == 1), "equilibrium"]).all()
        assert (out.loc[~known, ["premium_zone", "discount_zone"]] == 0).all().all()
        mid = (out["range_top"] + out["range_bottom"]) / 2
        pd.testing.assert_series_equal(out["equilibrium"], mid, check_names=False)

    def test_zigzag_summary(self):
        from quant.smart_money.engine import SmartMoneyEngine
        result = SmartMoneyEngine(lookback=3).compute(_zigzag())
        summary = result.summary()
        assert summary["trend"] == "bearish"
        assert result.zone == "discount"

    def test_nearest_order_block(self):
        from quant.smart_money.engine import SmartMoneyEngine
        result = SmartMoneyEngine().compute(_ohlcv())
        for direction in ("bullish", "bearish"):
            block = result.nearest_order_block(direction)
            assert block is None or block.direction == direction

    def test_multi_timeframe(self):
        from quant.smart_money.engine import SmartMoneyEngine
        daily = _ohlcv()
        weekly = daily.resample("W").agg({
            "open": "first", "high": "max", "low": "min",
            "close": "last", "volume": "sum",
        }).dropna()
        results = SmartMoneyEngine().compute_multi_timeframe({"1d": daily, "1w": weekly})
        assert set(results) == {"1d", "1w"}
        assert len(results["1w"].df) == len(weekly)

    def test_missing_column_raises(self):
        from quant.smart_money.engine import SmartMoneyEngine
        with pytest.raises(ValueError, match="missing columns"):
            SmartMoneyEngine().compute(_ohlcv().drop(columns=["volume"]))

    def test_too_few_bars_raises(self):
        from quant.smart_money.engine import SmartMoneyEngine
        with pytest.raises(ValueError, match="at least"):
            SmartMoneyEngine().compute(_ohlcv(5))


# ── No-lookahead ──────────────────────────────────────────────────────────────

class TestSmartMoneyNoLookahead:
    """Every per-bar column at bar k must be identical whether or not bars after k exist."""

    def test_truncation_invariance(self):
        from quant.smart_money.engine import SIGNAL_COLUMNS, SmartMoneyEngine
        df = _ohlcv()
        engine = SmartMoneyEngine()
        full = engine.compute(df).df[SIGNAL_COLUMNS].astype(float)
        for k in range(40, len(df), 13):
            partial = engine.compute(df.iloc[:k]).df[SIGNAL_COLUMNS].astype(float)
            np.testing.assert_allclose(
                partial.iloc[-1].to_numpy(), full.iloc[k - 1].to_numpy(),
                equal_nan=True, err_msg=f"lookahead at bar {k - 1}",
            )

    def test_corrupt_tail_leaves_history_unchanged(self):
        from quant.smart_money.engine import SIGNAL_COLUMNS, SmartMoneyEngine
        df = _ohlcv()
        corrupt = df.copy()
        corrupt.loc[corrupt.index[-10:], ["open", "high", "low", "close"]] = 999_999.0
        a = SmartMoneyEngine().compute(df).df[SIGNAL_COLUMNS].iloc[:-10]
        b = SmartMoneyEngine().compute(corrupt).df[SIGNAL_COLUMNS].iloc[:-10]
        pd.testing.assert_frame_equal(a, b)

    def test_swing_not_usable_before_confirmation(self):
        from quant.smart_money.bos_choch import confirmed_swing_levels, swing_points
        df = _ohlcv()
        lookback = 5
        swings = swing_points(df["high"], df["low"], lookback)
        levels = confirmed_swing_levels(df["high"], df["low"], lookback)
        pos = np.flatnonzero(swings["swing_high"].notna().to_numpy())[3]
        value = swings["swing_high"].iloc[pos]
        assert (levels["last_swing_high"].iloc[pos:pos + lookback] != value).all()
        assert levels["last_swing_high"].iloc[pos + lookback] == value

    def test_order_blocks_and_gaps_confirmed_after_formation(self):
        from quant.smart_money.fvg import find_fvgs
        from quant.smart_money.order_blocks import find_order_blocks
        df = _ohlcv()
        assert all(b.break_index > b.index
                   for b in find_order_blocks(df, include_mitigated=True))
        assert all(g.confirmed_index == g.index + 1
                   for g in find_fvgs(df, include_mitigated=True))
