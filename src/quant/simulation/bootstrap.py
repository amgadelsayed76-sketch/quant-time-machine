"""Historical block bootstrap: resamples returns in blocks to keep autocorrelation
and volatility clustering."""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_PATHS = 10_000


def clean_returns(returns: pd.Series | np.ndarray, min_obs: int = 30) -> np.ndarray:
    """Validate a return series and return it as a float array."""
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1:
        raise ValueError("returns must be one-dimensional")
    if not np.isfinite(r).all():
        raise ValueError("returns contain NaN or infinite values")
    if len(r) < min_obs:
        raise ValueError(f"need at least {min_obs} returns, got {len(r)}")
    return r


def block_bootstrap_indices(
    n_obs: int,
    n_paths: int,
    n_periods: int,
    block_size: int,
    rng: np.random.Generator,
    method: str = "circular",
) -> np.ndarray:
    """Index matrix (n_paths, n_periods) into the historical sample.

    circular   — fixed-length blocks, wrapping around the end of the sample.
    stationary — Politis-Romano: block lengths are geometric with mean block_size.
    """
    if block_size < 1:
        raise ValueError("block_size must be >= 1")
    if block_size > n_obs:
        raise ValueError(f"block_size {block_size} exceeds sample size {n_obs}")

    if method == "circular":
        n_blocks = -(-n_periods // block_size)
        starts = rng.integers(0, n_obs, size=(n_paths, n_blocks))
        idx = starts[:, :, None] + np.arange(block_size)
        return idx.reshape(n_paths, -1)[:, :n_periods] % n_obs

    if method == "stationary":
        t = np.arange(n_periods)
        new_block = rng.random((n_paths, n_periods)) < 1.0 / block_size
        new_block[:, 0] = True
        starts = rng.integers(0, n_obs, size=(n_paths, n_periods))
        block_start_t = np.maximum.accumulate(np.where(new_block, t, 0), axis=1)
        start_idx = np.take_along_axis(starts, block_start_t, axis=1)
        return (start_idx + t - block_start_t) % n_obs

    raise ValueError(f"unknown bootstrap method '{method}'")


def block_bootstrap_returns(
    returns: pd.Series | np.ndarray,
    n_paths: int = MIN_PATHS,
    n_periods: int | None = None,
    block_size: int = 20,
    seed: int | np.random.Generator | None = None,
    method: str = "circular",
) -> np.ndarray:
    """Resampled return matrix of shape (n_paths, n_periods)."""
    r = clean_returns(returns)
    rng = np.random.default_rng(seed)
    idx = block_bootstrap_indices(
        len(r), n_paths, n_periods or len(r), block_size, rng, method)
    return r[idx]


def block_bootstrap(
    returns: pd.Series,
    block_size: int = 20,
    n_paths: int = MIN_PATHS,
    n_periods: int | None = None,
    initial_capital: float = 10_000.0,
    seed: int | None = None,
    method: str = "circular",
) -> pd.DataFrame:
    """Block-bootstrapped equity curves, shape (n_periods + 1, n_paths)."""
    n_paths = max(n_paths, MIN_PATHS)
    sampled = block_bootstrap_returns(returns, n_paths, n_periods, block_size, seed, method)
    equity = initial_capital * np.cumprod(1.0 + sampled, axis=1)
    start = np.full((n_paths, 1), initial_capital)
    return pd.DataFrame(np.hstack([start, equity]).T)
