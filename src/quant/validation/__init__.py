"""RC5 Section 5 — Advanced Validation Engine.

IS_PAPER = True | READ_ONLY = True
"""
from quant.validation.rolling_window import RollingWindowValidator, RollingWindowResult
from quant.validation.sensitivity import ParameterSensitivity, SensitivityResult
from quant.validation.robustness_scorer import RobustnessScorer, RobustnessScore

__all__ = [
    "RollingWindowValidator",
    "RollingWindowResult",
    "ParameterSensitivity",
    "SensitivityResult",
    "RobustnessScorer",
    "RobustnessScore",
]
