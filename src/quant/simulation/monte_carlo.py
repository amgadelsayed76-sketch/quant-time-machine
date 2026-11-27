"""Monte Carlo engine: target-first / stop-first probabilities, expected R, drawdown CIs.

Time Machine rules (fixed, see .claude/rules/time-machine-simulation.md):
1. every run has a seed that is stored with its result (and appended to a run log);
2. nothing after the entry decision is used (`as_of`);
3. target and stop touched in one bar: stop first (conservative); OHLC mode models wicks;
4. costs and slippage are mandatory (`SimConfig.frictionless` marks a diagnostic run);
5. every result carries sampling and history-uncertainty intervals.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

from quant.base import SimulationEngine
from quant.config import project_root
from quant.data.local import validate_ohlcv
from quant.models.simulation import SimConfig, SimResult
from quant.simulation.bootstrap import (
    MIN_PATHS, block_bootstrap_indices, block_bootstrap_returns, clean_returns,
)
from quant.simulation.regime import classify_regimes, regime_bootstrap_returns

logger = logging.getLogger(__name__)

METHODS = ("bootstrap", "parametric", "regime")
LOG_ENV = "QUANT_SIM_LOG"            # set to "off" to disable the automatic run log
DEFAULT_LOG_DIR = Path("reports") / "simulations"
OUTER_RESAMPLES = 30                 # historical-sample resamples for the uncertainty band
INNER_PATHS = 2_000                  # paths simulated per resample
_AUTO = object()


def wilson_interval(successes: int, n: int, z: float = 1.96) -> list[float]:
    """95% Wilson score interval for a binomial proportion."""
    if n <= 0:
        return [0.0, 1.0]
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [float(max(0.0, centre - half)), float(min(1.0, centre + half))]


class MonteCarloEngine(SimulationEngine):
    """Simulate a single trade (entry / stop / target) over many price paths.

    `returns` / bars are per-bar data at the config's timeframe; `n_periods` is counted in bars.
    Use `run_from_ohlc` whenever open/high/low are available: `run` / `run_from_prices` see
    closes only, so a wick through the stop or target is not observed (intrabar_mode
    "close_only") and the result is NOT conservative.

    Costs: `transaction_cost_pct + slippage_pct` is charged on both entry and exit notional.
    A stop fills at the stop price (or at the bar's open when it gapped through it in OHLC mode;
    at the breaching close in close-only mode); a target fills at the target price.
    """

    def __init__(self, log_dir: str | Path | None | object = _AUTO) -> None:
        if log_dir is _AUTO:
            off = os.environ.get(LOG_ENV, "").lower() == "off"
            log_dir = None if off else project_root() / DEFAULT_LOG_DIR
        self.log_dir = Path(log_dir) if log_dir else None

    # ── Public API ────────────────────────────────────────────────────────────

    def run(
        self,
        returns: pd.Series,
        config: SimConfig,
        regimes: pd.Series | None = None,
        *,
        data_as_of: str | None = None,
        bars_dropped: int = 0,
        uncertainty: bool = True,
    ) -> SimResult:
        """Close-to-close simulation from simple returns (wicks not modelled).

        `uncertainty=False` skips the history-resampling band (point estimate and Monte Carlo
        interval only); use it for bulk calibration runs, never for a reported result.
        """
        direction = self._direction(config)
        seed = self._seed(config)
        rng = np.random.default_rng(seed)

        sampled = self._sample_returns(returns, config, regimes, rng, config.n_paths)
        prices = self._price_paths(sampled, config.entry_price)
        out = self._outcomes(prices, config, direction, None)
        band = (self._close_only_uncertainty(returns, config, regimes, direction, seed)
                if uncertainty else None)
        result = self._build(out, config, seed, "close_only", band,
                             data_as_of, len(returns) + 1, bars_dropped)
        self._disclose_drift(result, returns, config, regimes, direction, seed, out)
        return self._finish(result)

    def run_from_prices(
        self, close: pd.Series, config: SimConfig, as_of: pd.Timestamp | str | None = None,
        *, uncertainty: bool = True,
    ) -> SimResult:
        """Convenience wrapper: derive returns (and regimes) from closes known at `as_of`."""
        close, stamp, dropped = self._apply_as_of(close, as_of)
        returns = close.pct_change().dropna()
        regimes = classify_regimes(close).loc[returns.index] if config.method == "regime" else None
        return self.run(returns, config, regimes, data_as_of=stamp, bars_dropped=dropped,
                        uncertainty=uncertainty)

    def run_from_ohlc(
        self, bars: pd.DataFrame, config: SimConfig, as_of: pd.Timestamp | str | None = None,
        *, uncertainty: bool = True,
    ) -> SimResult:
        """Simulate whole bars (open, high, low, close relative to the previous close).

        Wicks are modelled. If target and stop are both touched inside one simulated bar, the
        stop is counted first. A bar that opens beyond the stop fills at the open.
        """
        if config.method != "bootstrap":
            raise ValueError("OHLC simulation supports method='bootstrap' only")
        bars, stamp, dropped = self._apply_as_of(bars, as_of)
        direction = self._direction(config)
        seed = self._seed(config)
        rng = np.random.default_rng(seed)

        rel = self._relative_bars(bars)
        sample = self._draw_bars(rel, config, rng, config.n_paths)
        prices, intrabar = self._bar_paths(sample, config.entry_price)
        out = self._outcomes(prices, config, direction, intrabar)
        band = self._ohlc_uncertainty(rel, config, direction, seed) if uncertainty else None
        result = self._build(out, config, seed, "ohlc_conservative", band,
                             stamp, len(bars), dropped)
        self._disclose_drift(result, rel[:, 3] - 1.0 if getattr(rel, "ndim", 1) == 2 and rel.shape[1] >= 4 else None,
                             config, None, direction, seed, out, neutral=False)
        return self._finish(result)

    @staticmethod
    def save(result: SimResult, directory: str | Path = "reports/simulations") -> Path:
        """Write the full result (config, seed, outputs) as JSON for reproducibility."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        stamp = result.computed_at.strftime("%Y%m%dT%H%M%S")
        path = directory / f"{result.config.symbol}_{stamp}_seed{result.seed_used}.json"
        path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        return path

    # ── Inputs ────────────────────────────────────────────────────────────────

    @staticmethod
    def _seed(config: SimConfig) -> int:
        if config.seed is not None:
            return config.seed
        return int(np.random.SeedSequence().generate_state(1)[0])

    @staticmethod
    def _apply_as_of(data, as_of):
        """Drop every bar stamped after the decision time. Returns (data, last stamp, n dropped)."""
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

    @staticmethod
    def _direction(config: SimConfig) -> int:
        entry, stop, target = config.entry_price, config.stop_price, config.target_price
        if min(entry, stop, target) <= 0:
            raise ValueError("entry, stop and target prices must be positive")
        if stop < entry < target:
            return 1
        if target < entry < stop:
            return -1
        raise ValueError(
            "stop and target must be on opposite sides of entry "
            f"(entry={entry}, stop={stop}, target={target})"
        )

    @staticmethod
    def _sample_returns(
        returns: pd.Series | np.ndarray,
        config: SimConfig,
        regimes: pd.Series | None,
        rng: np.random.Generator,
        n_paths: int,
    ) -> np.ndarray:
        if config.n_periods < 1:
            raise ValueError("n_periods must be >= 1")
        r = clean_returns(returns)
        if (r <= -1).any():
            raise ValueError("returns must be simple returns greater than -100%")
        shape = (n_paths, config.n_periods)

        if config.method == "bootstrap":
            return block_bootstrap_returns(r, n_paths, config.n_periods, config.block_size, rng)

        if config.method == "parametric":
            log_r = np.log1p(r)
            return np.expm1(rng.normal(log_r.mean(), log_r.std(ddof=1), size=shape))

        if config.method == "regime":
            if regimes is None:
                regimes = classify_regimes(pd.Series(np.cumprod(1.0 + r)))
            return regime_bootstrap_returns(
                r, regimes, n_paths, config.n_periods, config.block_size, config.regime, rng)

        raise ValueError(f"unknown method '{config.method}', expected one of {METHODS}")

    @staticmethod
    def _price_paths(sampled: np.ndarray, entry: float) -> np.ndarray:
        prices = entry * np.cumprod(1.0 + sampled, axis=1)
        return np.hstack([np.full((len(prices), 1), entry), prices])

    @staticmethod
    def _relative_bars(bars: pd.DataFrame) -> np.ndarray:
        """(n-1, 4): open, high, low, close of each bar divided by the previous close."""
        frame = validate_ohlcv(bars[["open", "high", "low", "close", "volume"]]
                               if "volume" in bars else bars.assign(volume=0.0)[
                                   ["open", "high", "low", "close", "volume"]])
        prev = frame["close"].shift(1)
        rel = (frame[["open", "high", "low", "close"]].div(prev, axis=0)).iloc[1:].to_numpy()
        if len(rel) < 30:
            raise ValueError(f"need at least 30 bars, got {len(rel)}")
        if (rel <= 0).any() or not np.isfinite(rel).all():
            raise ValueError("bars contain non-positive or non-finite prices")
        return rel

    @staticmethod
    def _draw_bars(rel, config, rng, n_paths) -> np.ndarray:
        if config.n_periods < 1:
            raise ValueError("n_periods must be >= 1")
        idx = block_bootstrap_indices(len(rel), n_paths, config.n_periods, config.block_size, rng)
        return rel[idx]                                   # (paths, periods, 4)

    @staticmethod
    def _bar_paths(sample: np.ndarray, entry: float):
        close = entry * np.cumprod(sample[..., 3], axis=1)
        prev_close = np.hstack([np.full((len(close), 1), entry), close[:, :-1]])
        opens, highs, lows = (prev_close * sample[..., k] for k in range(3))
        prices = np.hstack([np.full((len(close), 1), entry), close])
        return prices, (opens, highs, lows)

    # ── Evaluation ────────────────────────────────────────────────────────────

    @staticmethod
    def _outcomes(prices: np.ndarray, config: SimConfig, direction: int, bars) -> dict:
        n_paths, n_steps = prices.shape
        n_periods = n_steps - 1
        rows = np.arange(n_paths)
        entry, risk = config.entry_price, config.risk_per_share

        future = prices[:, 1:]
        if bars is None:
            ext_target = ext_stop = future
        else:
            opens, highs, lows = bars
            ext_target, ext_stop = (highs, lows) if direction == 1 else (lows, highs)
        hit_target = direction * (ext_target - config.target_price) >= 0
        hit_stop = direction * (ext_stop - config.stop_price) <= 0
        first_target = np.where(hit_target.any(axis=1), hit_target.argmax(axis=1), n_periods)
        first_stop = np.where(hit_stop.any(axis=1), hit_stop.argmax(axis=1), n_periods)

        target_first = first_target < first_stop
        stop_first = hit_stop.any(axis=1) & (first_stop <= first_target)   # same bar -> stop
        resolved = target_first | stop_first
        exit_step = np.where(resolved, np.minimum(first_target, first_stop) + 1, n_periods)

        exit_price = prices[rows, exit_step]
        if bars is not None:
            exit_open = bars[0][rows, np.maximum(exit_step - 1, 0)]
            gapped = direction * (exit_open - config.stop_price) <= 0
            exit_price = np.where(stop_first, np.where(gapped, exit_open, config.stop_price), exit_price)
        exit_price = np.where(target_first, config.target_price, exit_price)

        cost_rate = config.transaction_cost_pct + config.slippage_pct
        pnl = direction * (exit_price - entry) - (entry + exit_price) * cost_rate
        pnl_r = pnl / risk

        equity = 1.0 + direction * (prices / entry - 1.0)
        exit_equity = 1.0 + direction * (exit_price / entry - 1.0)
        after_exit = np.arange(n_steps)[None, :] >= exit_step[:, None]
        equity = np.where(after_exit, exit_equity[:, None], equity)
        peak = np.maximum.accumulate(equity, axis=1)
        max_dd = np.clip((1.0 - equity / peak).max(axis=1), 0.0, 1.0)
        return {"n_paths": n_paths, "target_first": target_first, "stop_first": stop_first,
                "resolved": resolved, "pnl": pnl, "pnl_r": pnl_r, "max_dd": max_dd, "equity": equity}

    def _build(self, out, config, seed, mode, uncertainty, data_as_of, bars_used, dropped) -> SimResult:
        n = out["n_paths"]
        t, s = int(out["target_first"].sum()), int(out["stop_first"].sum())
        ci = np.percentile(out["pnl_r"], [5, 25, 50, 75, 95])
        dd = np.percentile(out["max_dd"], [5, 50, 95])
        eq = np.percentile(out["equity"], [5, 50, 95], axis=0)
        # QTM-011 / Section 15: risk metrics on the full pnl_r distribution
        pnl_r = out["pnl_r"]
        prob_profit = float((pnl_r > 0).mean())
        var_95 = float(-np.percentile(pnl_r, 5))
        _tail_cut = float(np.percentile(pnl_r, 5))
        _tail = pnl_r[pnl_r <= _tail_cut]
        es_95 = float(-np.mean(_tail)) if len(_tail) > 0 else var_95
        return SimResult(
            config=config,
            prob_target_first=t / n,
            prob_stop_first=s / n,
            prob_neither=float((~out["resolved"]).mean()),
            expected_r=float(out["pnl_r"].mean()),
            expected_pnl_pct=float(out["pnl"].mean() / config.entry_price),
            median_max_drawdown=float(dd[1]), p5_max_drawdown=float(dd[0]), p95_max_drawdown=float(dd[2]),
            ci_p5=float(ci[0]), ci_p25=float(ci[1]), ci_p50=float(ci[2]),
            ci_p75=float(ci[3]), ci_p95=float(ci[4]),
            equity_p5=eq[0].tolist(), equity_p50=eq[1].tolist(), equity_p95=eq[2].tolist(),
            n_paths_run=n, seed_used=seed,
            prob_target_ci95=wilson_interval(t, n),
            prob_stop_ci95=wilson_interval(s, n),
            prob_neither_ci95=wilson_interval(n - t - s, n),
            history_uncertainty=uncertainty,
            intrabar_mode=mode,
            data_as_of=data_as_of, bars_used=bars_used, bars_dropped_after_as_of=dropped,
            frictionless=config.frictionless,
            prob_profit=prob_profit,
            var_95=var_95,
            es_95=es_95,
        )

    # A sample whose average return is this large (per year, fraction) is flagged in the result.
    DRIFT_FLAG = 0.25

    def _disclose_drift(self, result, returns, config, regimes, direction, seed, out, neutral: bool = True) -> None:
        """MP-016: say how much of the probability comes from the sample's own drift.

        Records the sample's mean return and its annualised value; for close-only runs also re-runs the same
        seed with the mean removed (probabilities of target/stop first). When the annualised drift is
        >= DRIFT_FLAG a plain-language `drift_disclosure` is attached to the result.
        """
        if returns is None:
            return
        r = clean_returns(returns)
        if len(r) == 0:
            return
        mu = float(np.mean(r))
        ann = float((1.0 + mu) ** 252 - 1.0) if mu > -1.0 else None
        result.sample_mean_return_per_bar = mu
        result.sample_drift_annualized = ann
        if neutral:
            try:
                rn = (returns - mu) if isinstance(returns, pd.Series) else np.asarray(returns, dtype=float) - mu
                if not (clean_returns(rn) <= -1.0).any():
                    sampled = self._sample_returns(rn, config, regimes, np.random.default_rng(seed), config.n_paths)
                    o2 = self._outcomes(self._price_paths(sampled, config.entry_price), config, direction, None)
                    result.prob_target_first_drift_neutral = float(o2["target_first"].mean())
                    result.prob_stop_first_drift_neutral = float(o2["stop_first"].mean())
            except ValueError:
                pass
        if ann is not None and abs(ann) >= self.DRIFT_FLAG:
            msg = ("The historical sample drifts %+.0f%% a year and the simulated paths inherit that drift, so "
                   "the probability of reaching the target first (%.1f%%) partly reflects the past trend."
                   % (ann * 100, result.prob_target_first * 100))
            if result.prob_target_first_drift_neutral is not None:
                msg += " With the drift removed (same seed): %.1f%%." % (result.prob_target_first_drift_neutral * 100)
            result.drift_disclosure = msg

    def _finish(self, result: SimResult) -> SimResult:
        """Append the run (config, seed, outputs) to the run log so any result can be repeated."""
        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            with open(self.log_dir / "runs.jsonl", "a", encoding="utf-8") as fh:
                fh.write(result.model_dump_json() + "\n")
        logger.info("MonteCarlo %s: %s", result.config.symbol, result.summary())
        return result

    # ── Uncertainty from the limited history ──────────────────────────────────

    @staticmethod
    def _summarise(rows: list[tuple[float, float, float]], n_obs: int, skipped: int) -> dict | None:
        if not rows:
            return None
        a = np.array(rows)
        p = np.percentile(a, [5, 50, 95], axis=0)
        return {
            "n_resamples": len(rows), "n_skipped": skipped, "history_bars": n_obs,
            "prob_target_p5": float(p[0, 0]), "prob_target_p50": float(p[1, 0]), "prob_target_p95": float(p[2, 0]),
            "prob_stop_p5": float(p[0, 1]), "prob_stop_p50": float(p[1, 1]), "prob_stop_p95": float(p[2, 1]),
            "expected_r_p5": float(p[0, 2]), "expected_r_p50": float(p[1, 2]), "expected_r_p95": float(p[2, 2]),
            "note": "spread of the estimate when the historical sample is resampled in blocks; "
                    "includes Monte Carlo noise of 2,000 paths per resample",
        }

    def _close_only_uncertainty(self, returns, config, regimes, direction, seed) -> dict | None:
        r = clean_returns(returns)
        reg = None if regimes is None else np.asarray(regimes, dtype=object)
        rows, skipped = [], 0
        for b in range(OUTER_RESAMPLES):
            rng = np.random.default_rng([seed, b + 1])
            idx = block_bootstrap_indices(len(r), 1, len(r), min(config.block_size, len(r)), rng)[0]
            try:
                sampled = self._sample_returns(
                    r[idx], config, None if reg is None else reg[idx], rng, INNER_PATHS)
            except ValueError:
                skipped += 1
                continue
            out = self._outcomes(self._price_paths(sampled, config.entry_price), config, direction, None)
            rows.append((out["target_first"].mean(), out["stop_first"].mean(), out["pnl_r"].mean()))
        return self._summarise(rows, len(r), skipped)

    def _ohlc_uncertainty(self, rel, config, direction, seed) -> dict | None:
        rows = []
        for b in range(OUTER_RESAMPLES):
            rng = np.random.default_rng([seed, b + 1])
            idx = block_bootstrap_indices(len(rel), 1, len(rel), min(config.block_size, len(rel)), rng)[0]
            sample = self._draw_bars(rel[idx], config, rng, INNER_PATHS)
            prices, intrabar = self._bar_paths(sample, config.entry_price)
            out = self._outcomes(prices, config, direction, intrabar)
            rows.append((out["target_first"].mean(), out["stop_first"].mean(), out["pnl_r"].mean()))
        return self._summarise(rows, len(rel), 0)


# ── Trade-sequence Monte Carlo (reshuffles a backtest's trade returns) ───────

def simulate(
    returns: pd.Series,
    n_trades: int,
    n_paths: int = MIN_PATHS,
    initial_capital: float = 10_000.0,
    seed: int | None = None,
) -> pd.DataFrame:
    """Equity curves from resampling historical trade returns with replacement.

    Returns a DataFrame of shape (n_trades + 1, n_paths); at least 10,000 paths.
    """
    n_paths = max(n_paths, MIN_PATHS)
    r = clean_returns(returns, min_obs=1)
    rng = np.random.default_rng(seed)
    sampled = rng.choice(r, size=(n_paths, n_trades), replace=True)
    equity = initial_capital * np.cumprod(1.0 + sampled, axis=1)
    start = np.full((n_paths, 1), initial_capital)
    return pd.DataFrame(np.hstack([start, equity]).T)


def summary(equity_curves: pd.DataFrame, percentiles: list[int] | None = None) -> pd.DataFrame:
    """Percentile bands of a set of equity curves, one row per step."""
    pcts = percentiles or [5, 50, 95]
    return pd.DataFrame({f"p{p}": equity_curves.quantile(p / 100, axis=1) for p in pcts})
