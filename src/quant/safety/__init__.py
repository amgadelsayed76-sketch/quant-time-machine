"""Safety subsystem — Kill Switch and safety validation.

IS_PAPER = True | EXECUTION_BLOCKED = True | READ_ONLY = True
"""
from quant.safety.kill_switch import KS, IS_PAPER, EXECUTION_BLOCKED, READ_ONLY, SafetyFlagError

__all__ = ["KS", "IS_PAPER", "EXECUTION_BLOCKED", "READ_ONLY", "SafetyFlagError"]
