"""Time-to-Target Probability Engine — QTM v1.1.0.

IS_PAPER=True | EXECUTION_BLOCKED=True | READ_ONLY=True
No real trading under any circumstances.

Computes a probability matrix P[target_j, horizon_i] = probability that
the entry price reaches target_j before the stop level, within horizon_i
trading sessions (First Passage Time approach).

Three independent simulation models:
  "bootstrap" — block bootstrap (preserves autocorrelation)
  "gbm"       — geometric Brownian motion (parametric)
  "regime"    — regime-aware block bootstrap (bull/bear/sideways)

This module is completely independent of MonteCarloEngine; it does not
import from monte_carlo.py and does not modify any existing engine.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

from quant.config import project_root
from quant.data.local import validate_ohlcv
from quant.models.time_to_target import FPTStats, TTTConfig, TTTResult
from quant.simulation.bootstrap import (
    MIN_PATHS, block_bootstrap_indices, block_bootstrap_returns, clean_returns,
)
from quant.simulation.regime import classify_regimes, regime_bootstrap_returns

logger = logging.getLogger(__name__)

LOG_ENV = "QUANT_TTT_LOG"
DEFAULT_LOG_DIR = Path("reports") / "simulations" / "ttt"
OUTER_RESAMPLES = 30   # history-resampling outer loop (uncertainty band)
INNER_PATHS = 2_000    # paths per history resample
_AUTO = object()

# Drift disclosure threshold (same as MonteCarloEngine)
DRIFT_FLAG = 0.25


def _wilson_interval(successes: int, n: int, z: float = 1.96) -> list[float]:
    """95% Wilson score interval for a binomial proportion."""
    if n <= 0:
        return [0.0, 1.0]
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [float(max(0.0, centre - half)), float(min(1.0, centre + half))]


def _apply_as_of(data, as_of):
    """Drop every bar stamped after the decision time."""
    if as_of is None:
        stamp = str(data.index[-1]) if len(data) else None
        return data, stamp, 0
    if not isinstance(data.index, pd.DatetimeIndex):
        raise ValueError("as_of needs a DatetimeIndex")
    cutoff = pd.Timestamp(as_of)
    if data.index.tz is not None and cutoff.tzinfo is None:
        cutoff = cutoff.tz_localize(data.index.tz)
    kept = data.loc[:cutoff]
    if kept.empty:
        raise ValueError("no bars available at or before as_of")
    return kept, str(kept.index[-1]), len(data) - len(kept)


def _sample_paths(
    returns: np.ndarray,
    config: TTTConfig,
    regimes: "pd.Series | None",
    rng: np.random.Generator,
    n_paths: int,
    n_periods: int,
) -> np.ndarray:
    """Return price paths (n_paths, n_periods) relative to entry=1.0."""
    if config.model == "bootstrap":
        sampled = block_bootstrap_returns(
            returns, n_paths, n_periods, config.block_size, rng)

    elif config.model == "gbm":
        log_r = np.log1p(returns)
        sampled = np.expm1(rng.normal(log_r.mean(), log_r.std(ddof=1),
                                       size=(n_paths, n_periods)))

    elif config.model == "regime":
        if regimes is None:
            regimes = classify_regimes(pd.Series(np.cumprod(1.0 + returns)))
        sampled = regime_bootstrap_returns(
            returns, regimes, n_paths, n_periods,
            config.block_size, None, rng)

    else:
        raise ValueError(f"unknown model '{config.model}'")

    prices = config.entry_price * np.cumprod(1.0 + sampled, axis=1)
    return prices   # (n_paths, n_periods)


def _compute_matrices(
    path_prices: np.ndarray,
    config: TTTConfig,
    n_paths: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute prob_target, prob_stop, prob_neither matrices.

    Returns three arrays of shape (n_targets, n_horizons).

    Uses cost-adjusted effective levels:
      effective_target_j = tau_j / (1 - cost_rate)   <- price must exceed this to net out
      effective_stop      = stop  * (1 + cost_rate)   <- conservative stop fill
    """
    cost = config.cost_rate
    targets = config.target_prices
    stop = config.stop_price
    horizons = config.horizons
    max_H = config.max_horizon

    n_tgt = len(targets)
    n_hor = len(horizons)

    prob_target  = np.zeros((n_tgt, n_hor))
    prob_stop    = np.zeros((n_tgt, n_hor))
    prob_neither = np.zeros((n_tgt, n_hor))

    # Effective levels after costs
    eff_targets = [tau / (1.0 - cost) if cost < 1.0 else tau for tau in targets]
    eff_stop = stop * (1.0 + cost)

    # Stop: first bar where price <= eff_stop
    hit_stop_arr = path_prices <= eff_stop   # (n_paths, max_H)
    T_stop = np.where(
        hit_stop_arr.any(axis=1),
        hit_stop_arr.argmax(axis=1),
        max_H,
    )   # (n_paths,) — bar index (0-based), max_H means never

    for ti, (tau, eff_tau) in enumerate(zip(targets, eff_targets)):
        hit_target_arr = path_prices >= eff_tau   # (n_paths, max_H)
        T_target = np.where(
            hit_target_arr.any(axis=1),
            hit_target_arr.argmax(axis=1),
            max_H,
        )   # (n_paths,)

        for hi, H in enumerate(horizons):
            # T_target and T_stop are 0-based bar indices.
            # "within H sessions" means T < H (bar index 0..H-1).
            target_first = (T_target < T_stop) & (T_target < H)
            stop_first   = (T_stop <= T_target) & (T_stop < H)

            pt = float(target_first.mean())
            ps = float(stop_first.mean())
            pn = max(0.0, 1.0 - pt - ps)   # floating-point safety

            prob_target[ti, hi]  = pt
            prob_stop[ti, hi]    = ps
            prob_neither[ti, hi] = pn

    return prob_target, prob_stop, prob_neither


def _compute_fpt_stats(
    path_prices: np.ndarray,
    config: TTTConfig,
    n_paths: int,
) -> list[FPTStats]:
    """Compute First Passage Time statistics per target (unconditional on stop)."""
    cost = config.cost_rate
    max_H = config.max_horizon
    stats = []
    for pct, tau in zip(config.target_pcts, config.target_prices):
        eff_tau = tau / (1.0 - cost) if cost < 1.0 else tau
        hit = path_prices >= eff_tau   # (n_paths, max_H)
        ever_hit = hit.any(axis=1)
        hit_rate = float(ever_hit.mean())

        fpt = hit.argmax(axis=1)[ever_hit]   # 0-based bar index
        if len(fpt) >= 10:
            fpt_median = float(np.median(fpt)) + 1.0   # 1-based sessions
            fpt_p25    = float(np.percentile(fpt, 25)) + 1.0
            fpt_p75    = float(np.percentile(fpt, 75)) + 1.0
            fpt_p90    = float(np.percentile(fpt, 90)) + 1.0
        else:
            fpt_median = fpt_p25 = fpt_p75 = fpt_p90 = None

        stats.append(FPTStats(
            target_pct=pct,
            target_price=round(tau, 4),
            hit_rate_unconditional=round(hit_rate, 4),
            fpt_median=fpt_median,
            fpt_p25=fpt_p25,
            fpt_p75=fpt_p75,
            fpt_p90=fpt_p90,
        ))
    return stats


def _wilson_matrices(
    prob_target: np.ndarray,
    prob_stop: np.ndarray,
    prob_neither: np.ndarray,
    n_paths: int,
) -> tuple[list, list, list]:
    """Wilson 95% CI for every cell."""
    n_tgt, n_hor = prob_target.shape

    def _ci_grid(probs):
        return [
            [_wilson_interval(int(round(probs[ti, hi] * n_paths)), n_paths)
             for hi in range(n_hor)]
            for ti in range(n_tgt)
        ]

    return _ci_grid(prob_target), _ci_grid(prob_stop), _ci_grid(prob_neither)


def _uncertainty_band(
    returns: np.ndarray,
    config: TTTConfig,
    regimes: "pd.Series | None",
    seed: int,
) -> dict | None:
    """History-resampling uncertainty band (same outer-loop as MonteCarloEngine)."""
    n = len(returns)
    rows = []
    skipped = 0
    for b in range(OUTER_RESAMPLES):
        rng = np.random.default_rng([seed, b + 1])
        idx = block_bootstrap_indices(n, 1, n, min(config.block_size, n), rng)[0]
        r_resamp = returns[idx]
        try:
            r_clean = clean_returns(r_resamp)
            path_prices = _sample_paths(r_clean, config, None, rng,
                                        INNER_PATHS, config.max_horizon)
            pt, ps, pn = _compute_matrices(path_prices, config, INNER_PATHS)
        except ValueError:
            skipped += 1
            continue
        rows.append((pt, ps, pn))

    if not rows:
        return None

    # aggregate per-cell p5/p50/p95 across resamples
    all_pt  = np.stack([r[0] for r in rows], axis=0)   # (resamples, n_tgt, n_hor)
    all_ps  = np.stack([r[1] for r in rows], axis=0)
    all_pn  = np.stack([r[2] for r in rows], axis=0)

    def pct_grid(arr):
        return {
            "p5":  np.percentile(arr, 5,  axis=0).tolist(),
            "p50": np.percentile(arr, 50, axis=0).tolist(),
            "p95": np.percentile(arr, 95, axis=0).tolist(),
        }

    return {
        "n_resamples": len(rows),
        "n_skipped": skipped,
        "history_bars": n,
        "prob_target":  pct_grid(all_pt),
        "prob_stop":    pct_grid(all_ps),
        "prob_neither": pct_grid(all_pn),
        "note": (
            "spread of estimate when the historical sample is resampled in blocks; "
            "includes Monte Carlo noise of 2,000 paths per resample"
        ),
    }


class TimeToTargetEngine:
    """Compute Time-to-Target probability matrices.

    Completely independent of MonteCarloEngine.
    IS_PAPER=True | EXECUTION_BLOCKED=True | READ_ONLY=True

    Usage:
        engine = TimeToTargetEngine()
        result = engine.run_from_prices(close_series, config)
        matrix = result.summary_matrix()
    """

    def __init__(self, log_dir=_AUTO) -> None:
        if log_dir is _AUTO:
            off = os.environ.get(LOG_ENV, "").lower() == "off"
            log_dir = None if off else project_root() / DEFAULT_LOG_DIR
        self.log_dir = Path(log_dir) if log_dir else None

    # ── Public API ─────────────────────────────────────────────────────────────

    def run(
        self,
        returns: pd.Series,
        config: TTTConfig,
        regimes: "pd.Series | None" = None,
        *,
        data_as_of: str | None = None,
        bars_dropped: int = 0,
        uncertainty: bool = True,
    ) -> TTTResult:
        """Run the Time-to-Target engine from a returns series.

        Args:
            returns:    close-to-close simple returns (1d or matching timeframe)
            config:     TTTConfig with targets, horizons, model, costs, seed
            regimes:    optional regime labels (required for model='regime')
            data_as_of: last bar timestamp used (enforces no-lookahead)
            bars_dropped: bars excluded after as_of (for audit)
            uncertainty: if True, runs 30-resample history uncertainty band
        """
        seed = self._resolve_seed(config)
        rng = np.random.default_rng(seed)

        r = clean_returns(returns)
        if regimes is None and config.model == "regime":
            regimes = classify_regimes(pd.Series(np.cumprod(1.0 + r)))

        # Generate price paths
        path_prices = _sample_paths(r, config, regimes, rng,
                                    config.n_paths, config.max_horizon)

        # Compute probability matrices
        prob_target, prob_stop, prob_neither = _compute_matrices(
            path_prices, config, config.n_paths)

        # Wilson CIs
        ci_target, ci_stop, ci_neither = _wilson_matrices(
            prob_target, prob_stop, prob_neither, config.n_paths)

        # FPT statistics
        fpt_stats = _compute_fpt_stats(path_prices, config, config.n_paths)

        # History uncertainty band
        band = _uncertainty_band(r, config, regimes, seed) if uncertainty else None

        # Drift disclosure
        mu, ann, disclosure = self._drift_info(r)

        result = TTTResult(
            config=config,
            seed_used=seed,
            bars_used=len(r) + 1,
            bars_dropped_after_as_of=bars_dropped,
            data_as_of=data_as_of,
            prob_target=prob_target.tolist(),
            prob_stop=prob_stop.tolist(),
            prob_neither=prob_neither.tolist(),
            prob_target_ci95=ci_target,
            prob_stop_ci95=ci_stop,
            prob_neither_ci95=ci_neither,
            fpt_stats=fpt_stats,
            history_uncertainty=band,
            sample_mean_return_per_bar=mu,
            sample_drift_annualized=ann,
            drift_disclosure=disclosure if ann and abs(ann) >= DRIFT_FLAG else None,
        )
        return self._finish(result)

    def run_from_prices(
        self,
        close: pd.Series,
        config: TTTConfig,
        as_of: "pd.Timestamp | str | None" = None,
        *,
        uncertainty: bool = True,
    ) -> TTTResult:
        """Convenience wrapper: derive returns from closes known at `as_of`."""
        close, stamp, dropped = _apply_as_of(close, as_of)
        returns = close.pct_change().dropna()
        regimes = (classify_regimes(close).loc[returns.index]
                   if config.model == "regime" else None)
        return self.run(returns, config, regimes,
                        data_as_of=stamp, bars_dropped=dropped,
                        uncertainty=uncertainty)

    def run_from_ohlc(
        self,
        bars: pd.DataFrame,
        config: TTTConfig,
        as_of: "pd.Timestamp | str | None" = None,
        *,
        uncertainty: bool = True,
    ) -> TTTResult:
        """Run from OHLCV bars (uses close returns; wicks not modelled for TTT)."""
        bars, stamp, dropped = _apply_as_of(bars, as_of)
        bars = validate_ohlcv(bars[["open", "high", "low", "close", "volume"]]
                              if "volume" in bars
                              else bars.assign(volume=0.0)[
                                  ["open", "high", "low", "close", "volume"]])
        close = bars["close"]
        return self.run_from_prices(close, config, as_of=None,
                                    uncertainty=uncertainty)

    @staticmethod
    def save(result: TTTResult, directory: "str | Path" = "reports/simulations/ttt") -> Path:
        """Write result as JSON for reproducibility."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        stamp = result.computed_at.strftime("%Y%m%dT%H%M%S")
        path = (directory
                / f"{result.config.symbol}_{result.config.model}_{stamp}_seed{result.seed_used}.json")
        path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        return path

    # ── Internals ──────────────────────────────────────────────────────────────

    @staticmethod
    def _resolve_seed(config: TTTConfig) -> int:
        if config.seed is not None:
            return config.seed
        return int(np.random.SeedSequence().generate_state(1)[0])

    @staticmethod
    def _drift_info(r: np.ndarray) -> tuple[float | None, float | None, str | None]:
        if len(r) == 0:
            return None, None, None
        mu = float(np.mean(r))
        ann = float((1.0 + mu) ** 252 - 1.0) if mu > -1.0 else None
        disclosure = None
        if ann is not None and abs(ann) >= DRIFT_FLAG:
            disclosure = (
                f"The historical sample drifts {ann * 100:+.0f}% a year and the simulated "
                f"paths inherit that drift, which inflates the probability of reaching "
                f"higher targets. Interpret target probabilities with this in mind."
            )
        return mu, ann, disclosure

    def _finish(self, result: TTTResult) -> TTTResult:
        """Append run to log and return."""
        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            with open(self.log_dir / "runs.jsonl", "a", encoding="utf-8") as fh:
                fh.write(result.model_dump_json() + "\n")
        logger.info("TTT %s model=%s seed=%s n_paths=%s",
                    result.config.symbol, result.config.model,
                    result.seed_used, result.config.n_paths)
        return result
