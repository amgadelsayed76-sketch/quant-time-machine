"""Weekly review measurements.

Every function takes real OHLCV frames ({symbol: DataFrame}) and returns plain,
JSON-serialisable dicts. Nothing is estimated from data that is not provided:
a section with no usable data reports n = 0 and None values.
"""
from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from quant.backtesting import STRATEGIES, BacktestConfig, run_backtest, walk_forward
from quant.data.local import resample_ohlcv
from quant.data.outliers import flag_outlier_bars
from quant.indicators.volatility import atr
from quant.levels.support_resistance import find_levels
from quant.models.level import LevelKind
from quant.models.simulation import SimConfig
from quant.simulation import MonteCarloEngine
from quant.smart_money.engine import SIGNAL_COLUMNS, SmartMoneyEngine
from quant.smart_money.order_blocks import find_order_blocks

logger = logging.getLogger(__name__)

DEFAULT_GRIDS: dict[str, dict[str, list]] = {
    "trend_pullback": {"rsi_max": [40, 50], "atr_mult": [1.5, 2.0, 3.0]},
    "support_bounce": {"touch_tol": [0.005, 0.01, 0.02], "atr_buffer": [0.5, 1.0]},
    "smart_money_ob": {"reward_risk": [2.0, 2.5, 3.0], "require_fvg": [True, False]},
}
COST_SCENARIOS = {"zero": 0.0, "default": 1.0, "double": 2.0}
MIN_REVIEW_BARS = 300     # the calibration / look-ahead / support-resistance windows start at 300 bars


def _num(x: Any, digits: int = 4) -> float | None:
    return None if x is None or not np.isfinite(x) else round(float(x), digits)


def _prop_se(p: float, n: int) -> float | None:
    return _num(np.sqrt(p * (1 - p) / n)) if n > 0 else None


def _mean_se(values: pd.Series | np.ndarray) -> tuple[float | None, float | None]:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return (_num(v.mean()) if len(v) else None), None
    return _num(v.mean()), _num(v.std(ddof=1) / np.sqrt(len(v)))


# ── 1. Data quality and coverage ──────────────────────────────────────────────

def data_quality(frames: dict[str, pd.DataFrame], today: pd.Timestamp) -> dict[str, dict]:
    out = {}
    for symbol, df in frames.items():
        gaps = df.index.to_series().diff().dt.days
        move = df["close"].pct_change().abs()
        flags = flag_outlier_bars(df)            # MP-036: flagged, never removed
        out[symbol] = {
            "outlier_bars": int(len(flags)),
            "outlier_bar_dates": [str(t.date()) if hasattr(t, "date") else str(t) for t in flags["timestamp"]][:5],
            "bars": len(df),
            "first": str(df.index[0].date()),
            "last": str(df.index[-1].date()),
            "stale_days": int((today - df.index[-1]).days),
            "gaps_gt5d": int((gaps > 5).sum()),
            "zero_volume": int((df["volume"] == 0).sum()),
            "max_abs_move": _num(move.max(), 3),
            "moves_gt_25pct": int((move > 0.25).sum()),
            "weekly_bars": len(resample_ohlcv(df, "1w")),
            "monthly_bars": len(resample_ohlcv(df, "1mo")),
        }
    return out


def coverage(frames: dict[str, pd.DataFrame], expected_adx: list[str]) -> dict:
    def is_adx(symbol: str) -> bool:
        s = symbol.upper()
        return s.endswith((".AD", ".ADX")) or s in {e.upper() for e in expected_adx}

    present = sorted(s for s in frames if is_adx(s))
    return {
        "timeframes_available": ["1d"],
        "timeframes_derived": ["1w", "1mo"],
        "intraday_available": False,
        "us_symbols": sorted(s for s in frames if not is_adx(s)),
        "adx_expected": list(expected_adx),
        "adx_present": present,
        "adx_missing": [e for e in expected_adx
                        if e.upper() not in {p.upper() for p in present}],
    }


# ── 2. Monte Carlo integrity and calibration ─────────────────────────────────

def monte_carlo_checks(
    frames: dict[str, pd.DataFrame],
    reference: str | None = None,
    seeds: int = 8,
    calib_step: int = 40,
    calib_start: int = 300,
    horizon: int = 60,
) -> dict:
    """Engine integrity on one reference symbol, then calibration on all symbols.

    Calibration: at historical checkpoints, use only data before the checkpoint
    to predict P(target first) / P(stop first) for a 2 ATR stop and 4 ATR target
    over `horizon` bars, and compare with what the next bars actually did.
    Windows overlap, so the effective sample is smaller than `calib_n`.
    """
    # Time Machine rules: OHLC (wick-aware, stop first when both touched), costs on, seeds recorded
    # in the review, and only bars before each checkpoint feed each prediction.
    engine = MonteCarloEngine(log_dir=None)
    ref = reference if reference in frames else next(iter(frames))
    df = frames[ref]
    last = float(df["close"].iloc[-1])
    a = float(atr(df["high"], df["low"], df["close"]).iloc[-1])
    base = dict(symbol=ref, entry_price=last, stop_price=last - 2 * a,
                target_price=last + 4 * a, n_periods=horizon)

    small = engine.run_from_ohlc(df, SimConfig(**base, n_paths=100, seed=7), uncertainty=False)
    r1 = engine.run_from_ohlc(df, SimConfig(**base, seed=7))
    r2 = engine.run_from_ohlc(df, SimConfig(**base, seed=7), uncertainty=False)
    probs = [engine.run_from_ohlc(df, SimConfig(**base, seed=s), uncertainty=False).prob_target_first
             for s in range(1, seeds + 1)]
    p = float(np.mean(probs))

    rows = []
    for symbol, frame in frames.items():
        close = frame["close"].to_numpy()
        high, low = frame["high"].to_numpy(), frame["low"].to_numpy()
        atr_arr = atr(frame["high"], frame["low"], frame["close"]).to_numpy()
        for k in range(calib_start, len(frame) - horizon, calib_step):
            if not np.isfinite(atr_arr[k - 1]):
                continue
            entry, stop, target = close[k - 1], close[k - 1] - 2 * atr_arr[k - 1], close[k - 1] + 4 * atr_arr[k - 1]
            res = engine.run_from_ohlc(frame.iloc[:k], SimConfig(
                symbol=symbol, entry_price=entry, stop_price=stop, target_price=target,
                n_periods=horizon, seed=1), uncertainty=False)
            hit_t = np.flatnonzero(high[k:k + horizon] >= target)
            hit_s = np.flatnonzero(low[k:k + horizon] <= stop)
            first_t = hit_t[0] if len(hit_t) else horizon + 1
            first_s = hit_s[0] if len(hit_s) else horizon + 1
            # both touched inside one bar counts as the stop (conservative)
            rows.append((res.prob_target_first, res.prob_stop_first, first_t < first_s, first_s <= first_t and len(hit_s) > 0))
    cal = pd.DataFrame(rows, columns=["pred_t", "pred_s", "real_t", "real_s"])
    n = len(cal)
    real_t = float(cal["real_t"].mean()) if n else None

    return {
        "reference_symbol": ref,
        "paths_when_100_requested": small.n_paths_run,
        "same_seed_identical": bool(r1.expected_r == r2.expected_r and r1.equity_p5 == r2.equity_p5),
        "prob_sum": round(r1.prob_target_first + r1.prob_stop_first + r1.prob_neither, 6),
        "ci_ordered": bool(r1.ci_p5 <= r1.ci_p25 <= r1.ci_p50 <= r1.ci_p75 <= r1.ci_p95),
        "ci_p5_p95": [round(r1.ci_p5, 2), round(r1.ci_p95, 2)],
        "prob_target_reference": round(r1.prob_target_first, 4),
        "prob_stop_reference": round(r1.prob_stop_first, 4),
        "prob_target_reference_ci95_mc": [round(x, 4) for x in r1.prob_target_ci95],
        "prob_target_reference_history_p5_p95": (
            [round(r1.history_uncertainty["prob_target_p5"], 4), round(r1.history_uncertainty["prob_target_p95"], 4)]
            if r1.history_uncertainty else None),
        "intrabar_mode": r1.intrabar_mode,
        "costs_pct_per_side": [r1.config.transaction_cost_pct, r1.config.slippage_pct],
        "data_as_of": r1.data_as_of,
        "seeds": {"reference": 7, "seed_variation": list(range(1, seeds + 1)), "calibration": 1},
        "seed_sd_prob_target": _num(np.std(probs, ddof=1)),
        "binomial_se": _num(np.sqrt(p * (1 - p) / 10_000)),
        "calib_n": n,
        "pred_target": _num(cal["pred_t"].mean()) if n else None,
        "real_target": _num(real_t) if n else None,
        "pred_stop": _num(cal["pred_s"].mean()) if n else None,
        "real_stop": _num(cal["real_s"].mean()) if n else None,
        "calib_gap_target": _num(real_t - cal["pred_t"].mean()) if n else None,
        "calib_gap_se": _prop_se(real_t, n) if n else None,
    }


# ── 3. Order blocks, liquidity sweeps, support / resistance ──────────────────

def _summ(excess: list[float], raw: list[float]) -> dict:
    mean, se = _mean_se(excess)
    return {"n": len(excess), "mean_fwd": _num(np.mean(raw)) if raw else None,
            "excess": mean, "se": se,
            "hit": _num(np.mean(np.asarray(raw) > 0), 3) if raw else None}


def smc_checks(
    frames: dict[str, pd.DataFrame],
    ob_horizon: int = 10,
    sweep_horizon: int = 5,
    sr_start: int = 300,
    sr_step: int = 50,
) -> dict:
    """Forward behaviour after SMC events, as excess over the symbol's own average.

    Order block: first return into the zone after the break that confirmed it,
    forward return from that bar's close (direction-signed). Sweeps: from the
    sweep bar's close. Excess = signed return minus sign * symbol average, so a
    rising market is not credited to the signal.
    """
    ob = {"bullish": ([], []), "bearish": ([], [])}
    sw_ex, sw_raw = [], []
    sr = []

    for symbol, df in frames.items():
        c, hi, lo = (df[k].to_numpy(dtype=float) for k in ("close", "high", "low"))
        n = len(df)

        def forward(h: int) -> np.ndarray:
            out = np.full(n, np.nan)
            if n > h:
                out[:n - h] = c[h:] / c[:n - h] - 1
            return out

        fwd_ob, fwd_sw = forward(ob_horizon), forward(sweep_horizon)
        base_ob, base_sw = np.nanmean(fwd_ob), np.nanmean(fwd_sw)

        for block in find_order_blocks(df, include_mitigated=True):
            window = range(block.break_index + 1, n - ob_horizon)
            if block.direction == "bullish":
                touch = next((i for i in window if lo[i] <= block.top), None)
                sign = 1
            else:
                touch = next((i for i in window if hi[i] >= block.bottom), None)
                sign = -1
            if touch is not None:
                ob[block.direction][1].append(sign * fwd_ob[touch])
                ob[block.direction][0].append(sign * (fwd_ob[touch] - base_ob))

        signals = SmartMoneyEngine().compute(df).df
        for column, sign in (("sweep_below", 1), ("sweep_above", -1)):
            for i in np.flatnonzero(signals[column].to_numpy() == 1):
                if np.isfinite(fwd_sw[i]):
                    sw_raw.append(sign * fwd_sw[i])
                    sw_ex.append(sign * (fwd_sw[i] - base_sw))

        for k in range(sr_start, n - 25, sr_step):
            levels = find_levels(df.iloc[max(0, k - 250):k])
            for want, kind in ((LevelKind.SUPPORT, "support"), (LevelKind.RESISTANCE, "resistance")):
                candidates = [lv for lv in levels if lv.kind == want]
                if not candidates:
                    continue
                level = candidates[0].price
                for j in range(k, k + 20):
                    if (lo[j] <= level * 1.005) if kind == "support" else (hi[j] >= level * 0.995):
                        seg = c[j:j + 6]
                        held = seg.min() >= level * 0.99 if kind == "support" else seg.max() <= level * 1.01
                        sr.append((kind, bool(held)))
                        break

    def hold(kind: str) -> dict:
        rows = [h for k, h in sr if k == kind]
        rate = float(np.mean(rows)) if rows else None
        return {"n": len(rows), "hold": _num(rate, 3),
                "se": _prop_se(rate, len(rows)) if rows else None}

    return {
        "ob_horizon_bars": ob_horizon,
        "order_blocks": {d: _summ(*ob[d]) for d in ob},
        "sweeps": _summ(sw_ex, sw_raw),
        "support": hold("support"),
        "resistance": hold("resistance"),
    }


# ── 4. Walk-forward and costs ─────────────────────────────────────────────────

def walk_forward_checks(
    frames: dict[str, pd.DataFrame],
    cfg: BacktestConfig,
    grids: dict[str, dict[str, list]] | None = None,
    strategies: dict | None = None,
) -> dict:
    grids = grids or DEFAULT_GRIDS
    strategies = strategies or STRATEGIES
    pooled: dict[str, dict[str, object]] = {}
    by_symbol: dict[str, dict] = {}
    for name, fn in strategies.items():
        trades, per = [], {}
        for symbol, df in frames.items():
            if len(df) < MIN_REVIEW_BARS:
                logger.debug(
                    "walk_forward_checks: %s skipped — %d bars < MIN_REVIEW_BARS=%d",
                    symbol, len(df), MIN_REVIEW_BARS,
                )
                continue
            wf = walk_forward(df, fn, grids.get(name, {}), cfg)
            m = wf.oos_metrics
            per[symbol] = {k: m[k] for k in ("n_trades", "win_rate", "profit_factor", "expectancy_r",
                                             "sharpe", "sortino", "max_drawdown", "cagr")}
            trades.append(wf.oos_trades)
        by_symbol[name] = per
        frames_with_trades = [t for t in trades if len(t)]
        if not frames_with_trades:
            pooled[name] = {"n": 0}
            continue
        t = pd.concat(frames_with_trades, ignore_index=True)
        rng = np.random.default_rng(1)
        boots = np.array([rng.choice(t["pnl_r"].to_numpy(), len(t)).mean() for _ in range(5000)])
        gross_profit, gross_loss = t.loc[t["pnl"] > 0, "pnl"].sum(), -t.loc[t["pnl"] < 0, "pnl"].sum()
        win = float((t["pnl"] > 0).mean())
        lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
        pooled[name] = {
            "n": len(t), "win": _num(win, 3), "win_se": _prop_se(win, len(t)),
            "avg_r": _num(t["pnl_r"].mean(), 3), "avg_r_se": _num((hi - lo) / 3.92),
            "avg_r_ci95": [round(lo, 2), round(hi, 2)],
            "pf": _num(gross_profit / gross_loss, 2) if gross_loss > 0 else None,
            "avg_sharpe": _num(np.mean([v["sharpe"] for v in per.values()]), 2),
            "avg_sortino": _num(np.mean([v["sortino"] for v in per.values()]), 2),
            "worst_dd": _num(min(v["max_drawdown"] for v in per.values())),
        }
    return {"pooled": pooled, "by_symbol": by_symbol}


def cost_sensitivity(
    frames: dict[str, pd.DataFrame], cfg: BacktestConfig, strategies: dict | None = None
) -> dict:
    """Fixed default parameters over the whole history (not out-of-sample)."""
    strategies = strategies or STRATEGIES
    out: dict[str, dict] = {}
    for label, factor in COST_SCENARIOS.items():
        # allow_frictionless=True for the "zero" scenario — it is a diagnostic baseline,
        # not a live strategy, so the frictionless guard must be bypassed intentionally.
        scenario = replace(cfg, commission_per_trade=cfg.commission_per_trade * factor,
                           slippage_pct=cfg.slippage_pct * factor,
                           allow_frictionless=(factor == 0.0))
        for name, fn in strategies.items():
            parts = [
                run_backtest(df, fn(df), scenario).trades
                for df in frames.values()
                if len(df) >= MIN_REVIEW_BARS
            ]
            t = pd.concat([p for p in parts if len(p)], ignore_index=True) if any(len(p) for p in parts) else None
            out.setdefault(name, {})[label] = (
                {"n": 0, "avg_r": None, "total_pnl": 0.0} if t is None else
                {"n": len(t), "avg_r": _num(t["pnl_r"].mean(), 3), "total_pnl": round(float(t["pnl"].sum()), 0)})
    return out


# ── 5. Look-ahead ─────────────────────────────────────────────────────────────

def lookahead_checks(
    frames: dict[str, pd.DataFrame], tail: int = 700, step: int = 57, start: int = 300,
    strategies: dict | None = None,
) -> list[list]:
    """Truncation test on real data: the signal row at bar k must be identical
    whether or not later bars exist. Returns the violations found ([] = clean)."""
    strategies = strategies or STRATEGIES
    violations: list[list] = []
    for symbol, frame in frames.items():
        d = frame.iloc[-tail:]
        begin = min(start, max(len(d) // 2, 60))
        full = {n: f(d) for n, f in strategies.items()}
        smc_full = SmartMoneyEngine().compute(d).df[SIGNAL_COLUMNS].astype(float)
        for k in range(begin, len(d), step):
            for name, fn in strategies.items():
                a = fn(d.iloc[:k]).iloc[-1].astype(float).to_numpy()
                b = full[name].iloc[k - 1].astype(float).to_numpy()
                if not np.allclose(a, b, equal_nan=True):
                    violations.append([symbol, name, k])
            part = SmartMoneyEngine().compute(d.iloc[:k]).df[SIGNAL_COLUMNS].astype(float).iloc[-1]
            if not np.allclose(part.to_numpy(), smc_full.iloc[k - 1].to_numpy(), equal_nan=True):
                violations.append([symbol, "smart_money", k])
    return violations


# ── Orchestration ─────────────────────────────────────────────────────────────

def run_review(
    frames: dict[str, pd.DataFrame],
    today: pd.Timestamp,
    cfg: BacktestConfig | None = None,
    grids: dict[str, dict[str, list]] | None = None,
    expected_adx: list[str] | None = None,
    max_stale_days: int = 4,
    calib_step: int = 40,
    calib_start: int = 300,
    la_step: int = 57,
    la_tail: int = 700,
    la_start: int = 300,
    sr_start: int = 300,
    min_bars: int = MIN_REVIEW_BARS,
) -> dict:
    if not frames:
        raise ValueError("no price data to review: data/raw has no OHLCV CSV files")
    cfg = cfg or BacktestConfig.from_yaml()
    # 2026-11-15 (owner's note on SPCX/CBRS): a recently listed symbol has too little history for the
    # calibration / walk-forward / look-ahead windows (they start at ~300 bars). It used to crash the whole
    # review ("not enough data"). Such symbols stay in the coverage and data-quality tables but are left out of
    # the measurements and listed under `skipped_short_history`.
    measured = {s: f for s, f in frames.items() if len(f) >= min_bars}
    skipped = {s: int(len(f)) for s, f in sorted(frames.items()) if len(f) < min_bars}
    if not measured:
        raise ValueError(f"no symbol has the {min_bars} bars the review needs (have: {skipped})")
    review = {
        "date": str(today.date()),
        "symbols": sorted(frames),
        "skipped_short_history": skipped,
        "min_bars_for_measurements": min_bars,
        "coverage": coverage(frames, expected_adx or []),
        "data": data_quality(frames, today),
        "monte_carlo": monte_carlo_checks(measured, calib_step=calib_step, calib_start=calib_start),
        "smc": smc_checks(measured, sr_start=sr_start),
    }
    wf = walk_forward_checks(measured, cfg, grids)
    review["walk_forward_pooled"] = wf["pooled"]
    review["walk_forward_by_symbol"] = wf["by_symbol"]
    review["cost_sensitivity"] = cost_sensitivity(measured, cfg)
    review["lookahead_violations"] = lookahead_checks(
        measured, tail=la_tail, step=la_step, start=la_start)

    mc: dict[str, Any] = review["monte_carlo"]  # type: ignore[assignment]
    review["integrity"] = {
        "monte_carlo_min_paths": mc["paths_when_100_requested"] >= 10_000,
        "monte_carlo_seed_reproducible": mc["same_seed_identical"],
        "monte_carlo_probabilities_sum_to_one": abs(mc["prob_sum"] - 1.0) < 1e-9,
        "monte_carlo_ci_ordered": mc["ci_ordered"],
        "no_lookahead": not review["lookahead_violations"],
        "data_fresh": all(d["stale_days"] <= max_stale_days for d in review["data"].values()),
        "no_zero_volume_or_gaps": all(d["zero_volume"] == 0 and d["gaps_gt5d"] == 0
                                      for d in review["data"].values()),
    }
    return review
