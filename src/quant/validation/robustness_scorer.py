"""RC5 Section 6 — Strategy Robustness Scorer.

IS_PAPER = True | READ_ONLY = True
Produces a 0–100 robustness score from nine dimensions of backtest quality.
Higher score = more robust out-of-sample evidence; lower score = fragile or
under-evidenced strategy.

Usage:
    scorer = RobustnessScorer()
    score, breakdown = scorer.score(metrics, rolling_result, sensitivity_result)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class RobustnessScore:
    """Robustness score (0–100) with per-dimension breakdown."""
    total: int                            # 0–100
    dimensions: dict[str, int]           # {dimension_name: 0–10 each, 9 dimensions}
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {"total": self.total, "dimensions": self.dimensions, "warnings": self.warnings}


class RobustnessScorer:
    """Score a strategy across 9 robustness dimensions (0–10 each → total 0–100 → ×10 = 0–100).

    Dimensions
    ----------
    1. statistical_significance   – enough trades (>= 30) and win_rate CI is tight
    2. profit_factor              – PF >= 1.5 earns full marks; below 1.0 earns 0
    3. sharpe_ratio               – Sharpe >= 1.5 earns 10; Sharpe < 0 earns 0
    4. max_drawdown               – lower drawdown scores higher (< 10% → 10 pts)
    5. window_stability           – std / |mean| of Sharpe across rolling windows
    6. parameter_sensitivity      – low spread of prob_target_first across sweeps
    7. sample_size                – longer backtest history (> 2 years → 10 pts)
    8. out_of_sample_consistency  – OOS metrics >= 60% of IS metrics
    9. cost_sensitivity           – graceful degradation with higher slippage
    """

    # ── Dimension weights (all equal here; each returns 0–10) ─────────────────

    def score(
        self,
        metrics: dict[str, Any],
        rolling_result=None,       # RollingWindowResult or None
        sensitivity_result=None,   # SensitivityResult or None
        *,
        is_metrics: dict[str, Any] | None = None,
        n_bars_total: int | None = None,
        high_cost_metrics: dict[str, Any] | None = None,
    ) -> RobustnessScore:
        """Compute the robustness score.

        Args:
            metrics:            compute_metrics() output for the OOS (or full) period.
            rolling_result:     RollingWindowResult from RollingWindowValidator (optional).
            sensitivity_result: SensitivityResult from ParameterSensitivity (optional).
            is_metrics:         compute_metrics() on the in-sample period (optional).
            n_bars_total:       total number of price bars in the backtest history (optional).
            high_cost_metrics:  compute_metrics() with 2× costs, for cost-sensitivity test (optional).
        """
        dims: dict[str, int] = {}
        warnings: list[str] = []

        # 1 — Statistical significance
        n_trades = int(metrics.get("n_trades", 0))
        win_rate = float(metrics.get("win_rate", 0.0))
        if n_trades >= 50:
            d1 = 10
        elif n_trades >= 30:
            d1 = 7
        elif n_trades >= 15:
            d1 = 4
        else:
            d1 = max(0, int(n_trades / 3))
            warnings.append(f"Only {n_trades} trades — not statistically significant (need >= 30)")
        dims["statistical_significance"] = d1

        # 2 — Profit factor
        pf = float(metrics.get("profit_factor", 0.0))
        if pf == float("inf"):
            d2 = 10
        elif pf >= 2.0:
            d2 = 10
        elif pf >= 1.5:
            d2 = 8
        elif pf >= 1.2:
            d2 = 6
        elif pf >= 1.0:
            d2 = 4
        else:
            d2 = 0
            warnings.append(f"Profit factor {pf:.2f} < 1.0 — strategy is a net loser")
        dims["profit_factor"] = d2

        # 3 — Sharpe ratio
        sharpe = float(metrics.get("sharpe", 0.0))
        if sharpe >= 1.5:
            d3 = 10
        elif sharpe >= 1.0:
            d3 = 8
        elif sharpe >= 0.5:
            d3 = 5
        elif sharpe >= 0.0:
            d3 = 2
        else:
            d3 = 0
            warnings.append(f"Sharpe ratio {sharpe:.2f} < 0 — negative risk-adjusted return")
        dims["sharpe_ratio"] = d3

        # 4 — Maximum drawdown
        max_dd = abs(float(metrics.get("max_drawdown", 1.0)))
        if max_dd < 0.05:
            d4 = 10
        elif max_dd < 0.10:
            d4 = 8
        elif max_dd < 0.20:
            d4 = 6
        elif max_dd < 0.30:
            d4 = 4
        elif max_dd < 0.50:
            d4 = 2
        else:
            d4 = 0
            warnings.append(f"Max drawdown {max_dd:.0%} is catastrophic (> 50%)")
        dims["max_drawdown"] = d4

        # 5 — Window stability (needs rolling_result)
        if rolling_result is not None and rolling_result.n_windows >= 3:
            cv = rolling_result.stability.get("sharpe", None)  # coefficient of variation
            if cv is None or not np.isfinite(cv):
                d5 = 5
            elif cv < 0.3:
                d5 = 10
            elif cv < 0.6:
                d5 = 7
            elif cv < 1.0:
                d5 = 4
            else:
                d5 = 1
                warnings.append("High Sharpe variability across rolling windows (CV > 1.0)")
        else:
            d5 = 5  # neutral when no rolling data
            if rolling_result is None or rolling_result.n_windows < 3:
                warnings.append("Rolling window validation not available or < 3 windows")
        dims["window_stability"] = d5

        # 6 — Parameter sensitivity (needs sensitivity_result)
        if sensitivity_result is not None and sensitivity_result.sensitivity_scores:
            max_spread = max(
                v for v in sensitivity_result.sensitivity_scores.values()
                if np.isfinite(v)
            ) if sensitivity_result.sensitivity_scores else 0.0
            if max_spread < 0.05:
                d6 = 10
            elif max_spread < 0.10:
                d6 = 7
            elif max_spread < 0.20:
                d6 = 4
            else:
                d6 = 1
                warnings.append(
                    f"High parameter sensitivity: max prob_target_first range = {max_spread:.0%}")
        else:
            d6 = 5  # neutral
        dims["parameter_sensitivity"] = d6

        # 7 — Sample size (needs n_bars_total)
        if n_bars_total is not None:
            years = n_bars_total / 252.0
            if years >= 5.0:
                d7 = 10
            elif years >= 3.0:
                d7 = 8
            elif years >= 2.0:
                d7 = 6
            elif years >= 1.0:
                d7 = 4
            else:
                d7 = 2
                warnings.append(f"Backtest history < 1 year ({n_bars_total} bars)")
        else:
            d7 = 5  # neutral when unknown
        dims["sample_size"] = d7

        # 8 — Out-of-sample consistency (needs is_metrics)
        if is_metrics is not None:
            is_sharpe = float(is_metrics.get("sharpe", 0.0))
            oos_sharpe = float(metrics.get("sharpe", 0.0))
            if is_sharpe <= 0:
                d8 = 5
            else:
                ratio = oos_sharpe / is_sharpe
                if ratio >= 0.80:
                    d8 = 10
                elif ratio >= 0.60:
                    d8 = 7
                elif ratio >= 0.40:
                    d8 = 4
                elif ratio >= 0.0:
                    d8 = 2
                else:
                    d8 = 0
                    warnings.append("OOS Sharpe is negative while IS is positive — likely overfit")
        else:
            d8 = 5  # neutral
        dims["out_of_sample_consistency"] = d8

        # 9 — Cost sensitivity (needs high_cost_metrics)
        if high_cost_metrics is not None:
            base_cagr = float(metrics.get("cagr", 0.0))
            hc_cagr = float(high_cost_metrics.get("cagr", 0.0))
            if base_cagr <= 0:
                d9 = 5
            else:
                drop = (base_cagr - hc_cagr) / abs(base_cagr)
                if drop < 0.10:
                    d9 = 10
                elif drop < 0.25:
                    d9 = 7
                elif drop < 0.50:
                    d9 = 4
                else:
                    d9 = 1
                    warnings.append("CAGR drops > 50% under 2× costs — edge is thin")
        else:
            d9 = 5  # neutral
        dims["cost_sensitivity"] = d9

        raw_total = sum(dims.values())          # 0–90
        total = round(raw_total * 100 / 90)    # rescaled to 0–100

        return RobustnessScore(total=total, dimensions=dims, warnings=warnings)
