"""MP-016 (maintenance 2026-11-15): the Monte Carlo result must disclose the drift it inherits from the sample."""
import numpy as np
import pandas as pd

from quant.models.simulation import SimConfig
from quant.simulation.monte_carlo import MonteCarloEngine


def _config(**kw):
    base = dict(symbol="TEST", entry_price=100.0, stop_price=90.0, target_price=115.0, n_paths=10000,
                n_periods=20, method="bootstrap", block_size=3, seed=42)
    base.update(kw)
    return SimConfig(**base)


def _returns(mean, n=400, sd=0.01, seed=5):
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0, sd, n)
    r = r - r.mean() + mean
    return pd.Series(r, index=pd.date_range("2024-01-02", periods=n, freq="B"))


def _engine():
    return MonteCarloEngine(log_dir=None)


def test_strong_uptrend_sample_is_flagged_and_neutral_probability_is_lower():
    res = _engine().run(_returns(0.004), _config(), uncertainty=False)       # ~ +175 %/yr drift
    assert res.sample_drift_annualized is not None and res.sample_drift_annualized > 0.25
    assert res.drift_disclosure and "drift" in res.drift_disclosure.lower()
    assert res.prob_target_first_drift_neutral is not None
    assert res.prob_target_first_drift_neutral < res.prob_target_first - 0.02     # the drift was inflating P(target)


def test_driftless_sample_has_no_disclosure_and_matching_neutral_probability():
    res = _engine().run(_returns(0.0), _config(), uncertainty=False)
    assert abs(res.sample_mean_return_per_bar) < 1e-9
    assert res.drift_disclosure is None
    assert abs(res.prob_target_first_drift_neutral - res.prob_target_first) < 0.01


def test_probabilities_themselves_are_unchanged_by_the_disclosure():
    a = _engine().run(_returns(0.002), _config(seed=7), uncertainty=False)
    b = _engine().run(_returns(0.002), _config(seed=7), uncertainty=False)
    assert a.prob_target_first == b.prob_target_first and a.prob_stop_first == b.prob_stop_first   # same seed, same number
    assert a.n_paths_run == 10000


def test_ohlc_run_records_drift_without_a_neutral_rerun():
    rng = np.random.default_rng(1)
    n = 200
    close = 100 * np.cumprod(1 + rng.normal(0.003, 0.01, n))
    open_ = np.r_[close[0], close[:-1]]
    bars = pd.DataFrame({"open": open_, "high": np.maximum(open_, close) * 1.004,
                         "low": np.minimum(open_, close) * 0.996, "close": close, "volume": 1000.0},
                        index=pd.date_range("2024-01-02", periods=n, freq="B"))
    res = _engine().run_from_ohlc(bars, _config(), uncertainty=False)
    assert res.sample_drift_annualized is not None
    assert res.prob_target_first_drift_neutral is None
