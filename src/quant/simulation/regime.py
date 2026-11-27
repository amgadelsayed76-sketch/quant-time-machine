"""Regime classification and regime-conditioned block bootstrap.

IS_PAPER = True | READ_ONLY = True

Two independent regime dimensions:
  1. Directional  — classify_regimes():      bull / bear / sideways
  2. Dynamics     — classify_dynamics():     trending / mean_reverting / random_walk

Use describe_regimes() to get both dimensions and regime statistics in one call.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from quant.simulation.bootstrap import MIN_PATHS, clean_returns

REGIMES = ("bull", "bear", "sideways")
DYNAMICS = ("trending", "mean_reverting", "random_walk")

# Hurst exponent thresholds for classify_dynamics
HURST_TRENDING = 0.55     # H > 0.55 → trending / momentum
HURST_MEAN_REV = 0.45     # H < 0.45 → mean reverting


@dataclass
class RegimeStats:
    """Per-directional-regime statistics for one historical price series."""
    regime: str
    n_bars: int
    frequency: float           # fraction of all labelled bars
    mean_return_per_bar: float
    std_return_per_bar: float
    median_duration_bars: float   # median run length in this regime
    max_duration_bars: int
    # dynamics breakdown inside this regime (trending / mean_reverting / random_walk)
    dynamics_breakdown: dict[str, float] = field(default_factory=dict)


@dataclass
class RegimeDescription:
    """Full regime characterisation for a price series."""
    directional_label: str         # most recent label from classify_regimes
    dynamics_label: str            # most recent label from classify_dynamics
    hurst_exponent: float
    variance_ratio: float          # VR(5): > 1 → trending, < 1 → mean-reverting
    per_regime_stats: dict[str, RegimeStats] = field(default_factory=dict)
    # Empirical transition matrix as a plain dict (from → {to: prob})
    transition_matrix: dict[str, dict[str, float]] = field(default_factory=dict)
    # Average regime duration in bars (across all three directional regimes)
    avg_duration_bars: float = 0.0
    # Fraction of bars with a known directional label
    labelled_fraction: float = 0.0


def classify_regimes(
    close: pd.Series, window: int = 50, threshold: float = 1.0
) -> pd.Series:
    """Label each bar bull / bear / sideways (None during warm-up). Causal.

    Uses the t-statistic of the mean return over the trailing `window` bars:
    above +threshold is bull, below -threshold is bear, otherwise sideways.
    """
    ret = close.pct_change()
    mean = ret.rolling(window).mean()
    std = ret.rolling(window).std()
    t_stat = mean / (std / np.sqrt(window))

    labels = pd.Series(None, index=close.index, dtype=object)
    labels[t_stat.abs() <= threshold] = "sideways"
    labels[t_stat > threshold] = "bull"
    labels[t_stat < -threshold] = "bear"
    labels[std == 0] = "sideways"
    return labels


def regime_transition_matrix(regimes: pd.Series) -> pd.DataFrame:
    """Empirical one-step transition probabilities between regimes.

    A regime that is never left in the sample (or never seen) maps to itself.
    """
    lab = np.asarray(regimes, dtype=object)
    counts = pd.DataFrame(0.0, index=REGIMES, columns=REGIMES)
    for a, b in zip(lab[:-1], lab[1:]):
        if a in REGIMES and b in REGIMES:
            counts.loc[a, b] += 1
    for name in REGIMES:
        if counts.loc[name].sum() == 0:
            counts.loc[name, name] = 1.0
    return counts.div(counts.sum(axis=1), axis=0)


def regime_bootstrap_returns(
    returns: pd.Series | np.ndarray,
    regimes: pd.Series | np.ndarray,
    n_paths: int = MIN_PATHS,
    n_periods: int = 20,
    block_size: int = 20,
    regime: str | None = None,
    seed: int | np.random.Generator | None = None,
    min_obs: int = 30,
) -> np.ndarray:
    """Block-bootstrap returns conditioned on market regime, shape (n_paths, n_periods).

    regime given — every path stays in that regime and samples only its history.
    regime None  — each path starts in the most recent regime and switches
                   according to the empirical transition matrix.

    Blocks never cross a regime boundary: a block ends early when the next
    historical bar belongs to a different regime than the path is in.
    """
    r = clean_returns(returns, min_obs)
    lab = np.asarray(regimes, dtype=object)
    if len(lab) != len(r):
        raise ValueError("returns and regimes must have the same length")
    if regime is not None and regime not in REGIMES:
        raise ValueError(f"unknown regime '{regime}', expected one of {REGIMES}")
    rng = np.random.default_rng(seed)

    names = [name for name in REGIMES if (lab == name).any()]
    if not names:
        raise ValueError("no classified regime bars in the sample")
    codes = np.full(len(r), -1)
    for k, name in enumerate(names):
        codes[lab == name] = k
    pools = [np.flatnonzero(codes == k) for k in range(len(names))]

    if regime is not None:
        available = len(pools[names.index(regime)]) if regime in names else 0
        if available < min_obs:
            raise ValueError(
                f"regime '{regime}' has only {available} historical bars (need {min_obs})"
            )
        state = np.full(n_paths, names.index(regime))
        cum_trans = None
    else:
        state = np.full(n_paths, codes[codes >= 0][-1])
        trans = regime_transition_matrix(pd.Series(lab)).loc[names, names].to_numpy()
        cum_trans = np.cumsum(trans / trans.sum(axis=1, keepdims=True), axis=1)
        cum_trans[:, -1] = 1.0

    n = len(r)
    idx = np.empty((n_paths, n_periods), dtype=np.int64)
    cur = np.zeros(n_paths, dtype=np.int64)
    run = np.zeros(n_paths, dtype=np.int64)
    for t in range(n_periods):
        if cum_trans is not None and t > 0:
            u = rng.random(n_paths)
            state = (u[:, None] >= cum_trans[state]).sum(axis=1)

        nxt = cur + 1
        can_continue = (
            (t > 0) & (run < block_size) & (nxt < n)
            & (codes[np.minimum(nxt, n - 1)] == state)
        )
        fresh = np.empty(n_paths, dtype=np.int64)
        for k, pool in enumerate(pools):
            mask = ~can_continue & (state == k)
            if mask.any():
                fresh[mask] = rng.choice(pool, size=int(mask.sum()))
        cur = np.where(can_continue, nxt, fresh)
        run = np.where(can_continue, run + 1, 1)
        idx[:, t] = cur

    return r[idx]


# ── Dynamics classification (trending / mean_reverting / random_walk) ─────────

def hurst_exponent(close: pd.Series | np.ndarray, min_lags: int = 2, max_lags: int = 20) -> float:
    """Estimate the Hurst exponent via the R/S (rescaled range) method.

    H > 0.55 → trending (persistent momentum)
    H ≈ 0.50 → random walk
    H < 0.45 → mean reverting (anti-persistent)

    Returns NaN when the series is too short or degenerate.
    """
    prices = np.asarray(close, dtype=float)
    prices = prices[np.isfinite(prices)]
    n_prices = len(prices)
    if n_prices < max(2 * max_lags, 20):
        return float("nan")

    # R/S must be applied to a stationary series: use log returns, not log prices.
    rets = np.diff(np.log(prices))
    n = len(rets)

    lags = [2 ** k for k in range(1, int(np.log2(n / 2)) + 1) if 2 ** k <= max_lags]
    if len(lags) < min_lags:
        return float("nan")

    rs_vals = []
    for lag in lags:
        sub_rs = []
        for start in range(0, n - lag, lag):
            chunk = rets[start: start + lag]
            if len(chunk) < 2:
                continue
            mean = chunk.mean()
            demeaned = chunk - mean
            cumdev = np.cumsum(demeaned)
            r = cumdev.max() - cumdev.min()
            s = chunk.std(ddof=1)
            if s > 0:
                sub_rs.append(r / s)
        if sub_rs:
            rs_vals.append((np.log(lag), np.log(np.mean(sub_rs))))

    if len(rs_vals) < min_lags:
        return float("nan")

    x = np.array([v[0] for v in rs_vals])
    y = np.array([v[1] for v in rs_vals])
    # OLS slope
    xm, ym = x.mean(), y.mean()
    denom = ((x - xm) ** 2).sum()
    return float((x - xm).dot(y - ym) / denom) if denom > 0 else float("nan")


def variance_ratio(returns: pd.Series | np.ndarray, q: int = 5) -> float:
    """Variance ratio VR(q) = Var(q-period return) / (q × Var(1-period return)).

    VR > 1 → momentum / trending (variance grows super-linearly)
    VR ≈ 1 → random walk
    VR < 1 → mean reverting (variance grows sub-linearly)

    Returns NaN when the series is too short.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 2 * q:
        return float("nan")

    var1 = float(np.var(r, ddof=1))
    if var1 == 0.0:
        return float("nan")

    # q-period returns: sum of non-overlapping blocks (conservative, no overlap bias)
    n_blocks = len(r) // q
    blocks = r[: n_blocks * q].reshape(n_blocks, q).sum(axis=1)
    varq = float(np.var(blocks, ddof=1))
    return varq / (q * var1)


def classify_dynamics(
    close: pd.Series | np.ndarray,
    window: int = 60,
    hurst_trending: float = HURST_TRENDING,
    hurst_mean_rev: float = HURST_MEAN_REV,
    vr_q: int = 5,
) -> pd.Series:
    """Classify each bar as trending / mean_reverting / random_walk.

    Uses a rolling Hurst exponent (causal, no lookahead) on the trailing
    `window` bars of close prices.  When Hurst is NaN (warm-up period),
    the label is None.

    Args:
        close:            price series (DatetimeIndex preferred).
        window:           trailing window for Hurst estimation (bars).
        hurst_trending:   threshold above which a bar is "trending" (default 0.55).
        hurst_mean_rev:   threshold below which a bar is "mean_reverting" (default 0.45).
        vr_q:             holding period for variance ratio (secondary confirmation).

    Returns:
        pd.Series of str labels aligned to close's index; None during warm-up.
    """
    prices = pd.Series(np.asarray(close, dtype=float), index=getattr(close, "index", None))
    n = len(prices)
    labels = pd.Series(None, index=prices.index, dtype=object)

    for i in range(window, n):
        chunk = prices.iloc[i - window: i + 1]
        h = hurst_exponent(chunk)
        if np.isnan(h):
            continue
        if h > hurst_trending:
            labels.iloc[i] = "trending"
        elif h < hurst_mean_rev:
            labels.iloc[i] = "mean_reverting"
        else:
            labels.iloc[i] = "random_walk"

    return labels


def _run_lengths(labels: np.ndarray, target: str) -> list[int]:
    """Return durations of consecutive runs of `target` in `labels`."""
    runs: list[int] = []
    cur = 0
    for lbl in labels:
        if lbl == target:
            cur += 1
        else:
            if cur > 0:
                runs.append(cur)
            cur = 0
    if cur > 0:
        runs.append(cur)
    return runs


def describe_regimes(
    close: pd.Series,
    *,
    directional_window: int = 50,
    directional_threshold: float = 1.0,
    dynamics_window: int = 60,
    vr_q: int = 5,
) -> RegimeDescription:
    """Full regime characterisation: directional + dynamics.

    Runs `classify_regimes` and `classify_dynamics` on `close`, then
    aggregates per-regime statistics and the transition matrix.

    Args:
        close:                  daily close price series (DatetimeIndex preferred).
        directional_window:     trailing window for classify_regimes.
        directional_threshold:  t-stat threshold for classify_regimes.
        dynamics_window:        trailing window for classify_dynamics (Hurst).
        vr_q:                   holding period for variance ratio.

    Returns:
        RegimeDescription with both regime labels, Hurst exponent, VR,
        per-regime stats, and the empirical transition matrix.
    """
    ret = close.pct_change()
    dir_labels = classify_regimes(close, window=directional_window,
                                   threshold=directional_threshold)
    dyn_labels = classify_dynamics(close, window=dynamics_window, vr_q=vr_q)

    # Hurst + VR on the full series (summary value for the whole history)
    full_hurst = hurst_exponent(close)
    full_vr = variance_ratio(ret.dropna(), q=vr_q)

    # most recent labels
    dir_arr = np.asarray(dir_labels, dtype=object)
    dyn_arr = np.asarray(dyn_labels, dtype=object)
    dir_valid = dir_arr[dir_arr != None]   # noqa: E711
    dyn_valid = dyn_arr[dyn_arr != None]   # noqa: E711
    latest_dir = str(dir_valid[-1]) if len(dir_valid) else "unknown"
    latest_dyn = str(dyn_valid[-1]) if len(dyn_valid) else "unknown"

    # labelled fraction
    n_total = len(dir_arr)
    n_labelled = int((dir_arr != None).sum())   # noqa: E711
    labelled_frac = n_labelled / n_total if n_total > 0 else 0.0

    # per-regime statistics
    ret_arr = ret.to_numpy()
    dir_index = dir_labels.index if hasattr(dir_labels, "index") else range(len(dir_labels))
    per_regime: dict[str, RegimeStats] = {}
    all_durations: list[int] = []
    for regime_name in REGIMES:
        mask = dir_arr == regime_name
        n_bars = int(mask.sum())
        if n_bars == 0:
            continue
        r_regime = ret_arr[mask]
        mean_ret = float(np.nanmean(r_regime))
        std_ret = float(np.nanstd(r_regime, ddof=1))

        runs = _run_lengths(dir_arr, regime_name)
        all_durations.extend(runs)
        med_dur = float(np.median(runs)) if runs else 0.0
        max_dur = max(runs) if runs else 0

        # dynamics breakdown inside this regime
        dyn_inside = dyn_arr[mask]
        breakdown: dict[str, float] = {}
        dyn_total = int((dyn_inside != None).sum())   # noqa: E711
        for d in DYNAMICS:
            count = int((dyn_inside == d).sum())
            breakdown[d] = round(count / dyn_total, 4) if dyn_total > 0 else 0.0

        per_regime[regime_name] = RegimeStats(
            regime=regime_name,
            n_bars=n_bars,
            frequency=round(n_bars / n_total, 4),
            mean_return_per_bar=round(mean_ret, 6),
            std_return_per_bar=round(std_ret, 6),
            median_duration_bars=round(med_dur, 1),
            max_duration_bars=max_dur,
            dynamics_breakdown=breakdown,
        )

    avg_dur = float(np.mean(all_durations)) if all_durations else 0.0

    # transition matrix as dict of dicts
    trans_df = regime_transition_matrix(dir_labels)
    trans_dict: dict[str, dict[str, float]] = {
        row: {col: round(float(trans_df.loc[row, col]), 4) for col in REGIMES}
        for row in REGIMES
    }

    return RegimeDescription(
        directional_label=latest_dir,
        dynamics_label=latest_dyn,
        hurst_exponent=round(full_hurst, 4) if np.isfinite(full_hurst) else float("nan"),
        variance_ratio=round(full_vr, 4) if np.isfinite(full_vr) else float("nan"),
        per_regime_stats=per_regime,
        transition_matrix=trans_dict,
        avg_duration_bars=round(avg_dur, 1),
        labelled_fraction=round(labelled_frac, 4),
    )
