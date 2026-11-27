"""RC5 Section 5 — Parameter Sensitivity Analysis.

IS_PAPER = True | READ_ONLY = True
Varies one SimConfig parameter at a time (OAT — One-At-a-Time) and reports
how the Monte Carlo outputs change.  High sensitivity to a parameter signals
fragility: the plan's probability estimates depend heavily on assumptions that
may not hold out-of-sample.

Usage:
    sens = ParameterSensitivity(engine, base_config, returns)
    result = sens.run(parameters={"n_periods": [10, 20, 40, 60]})
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from quant.models.simulation import SimConfig
from quant.simulation.monte_carlo import MonteCarloEngine


@dataclass
class SensitivityResult:
    """Sensitivity of Monte Carlo outputs to parameter changes."""
    base_metrics: dict[str, float]

    # {param_name: [{value, prob_target_first, prob_stop_first, expected_r}, ...]}
    sweeps: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    # {param_name: sensitivity_score} — range of prob_target_first across the sweep
    sensitivity_scores: dict[str, float] = field(default_factory=dict)

    # QTM-010 guard: set when base run prob_target_first + prob_stop_first < 0.5
    low_resolution_warning: bool = False


class ParameterSensitivity:
    """One-at-a-time parameter sensitivity for Monte Carlo SimConfig.

    Args:
        engine:      MonteCarloEngine instance (or None → creates one).
        base_config: the reference SimConfig all sweeps start from.
        returns:     historical return series used for every simulation.
    """

    # Fields allowed in a sensitivity sweep (must be numeric SimConfig attrs)
    ALLOWED_PARAMS = frozenset({
        "n_periods", "block_size", "n_paths",
        "transaction_cost_pct", "slippage_pct",
    })

    def __init__(
        self,
        engine: MonteCarloEngine | None,
        base_config: SimConfig,
        returns,
    ) -> None:
        self.engine = engine or MonteCarloEngine()
        self.base_config = base_config
        self.returns = returns

    def run(
        self,
        parameters: dict[str, list[Any]],
        *,
        uncertainty: bool = False,
    ) -> SensitivityResult:
        """Run OAT sweeps for every listed parameter.

        Args:
            parameters: {param_name: [v1, v2, ...]} — each value is used to
                        create a copy of base_config with that field set.
            uncertainty: when False (default) skips history resampling to keep
                         runs cheap; fine for sensitivity screening.

        Returns:
            SensitivityResult with one sweep per parameter.
        """
        for name in parameters:
            if name not in self.ALLOWED_PARAMS:
                raise ValueError(
                    f"Parameter '{name}' is not in the allowed sensitivity set "
                    f"{sorted(self.ALLOWED_PARAMS)}.  Changing entry/stop/target "
                    f"prices alters the trade definition, not sensitivity."
                )

        # Base run (same seed → reproducible reference)
        base = self.engine.run(self.returns, self.base_config, uncertainty=uncertainty)
        base_metrics = {
            "prob_target_first": base.prob_target_first,
            "prob_stop_first": base.prob_stop_first,
            "expected_r": round(base.expected_r, 4),
            "seed": base.seed_used,
            "n_paths": base.n_paths_run,
        }

        sweeps: dict[str, list[dict[str, Any]]] = {}
        scores: dict[str, float] = {}

        for param, values in parameters.items():
            rows: list[dict[str, Any]] = []
            for v in values:
                cfg = self.base_config.model_copy(update={param: v})
                try:
                    r = self.engine.run(self.returns, cfg, uncertainty=uncertainty)
                    rows.append({
                        "value": v,
                        "prob_target_first": round(r.prob_target_first, 4),
                        "prob_stop_first": round(r.prob_stop_first, 4),
                        "expected_r": round(r.expected_r, 4),
                        "seed": r.seed_used,
                    })
                except (ValueError, RuntimeError):
                    rows.append({"value": v, "error": "run_failed"})

            sweeps[param] = rows
            prob_vals = [row["prob_target_first"]
                         for row in rows if "prob_target_first" in row]
            scores[param] = round(max(prob_vals) - min(prob_vals), 4) if prob_vals else float("nan")

        low_res = (base.prob_target_first + base.prob_stop_first) < 0.50

        return SensitivityResult(
            base_metrics=base_metrics,
            sweeps=sweeps,
            sensitivity_scores=scores,
            low_resolution_warning=low_res,
        )
