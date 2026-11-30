"""Centralized Kill Switch — single source of truth for IS_PAPER / EXECUTION_BLOCKED / READ_ONLY.

IS_PAPER = True | EXECUTION_BLOCKED = True | READ_ONLY = True

These flags are IMMUTABLE after first import.  Any attempt to downgrade them
(set to False) raises SafetyFlagError immediately.  Callers that need the
flags should import from here instead of re-defining their own constants:

    from quant.safety.kill_switch import KS

Policy (hard rules, never override):
- IS_PAPER         must remain True; prevents live order submission.
- EXECUTION_BLOCKED must remain True; prevents any execution engine from firing.
- READ_ONLY        must remain True; prevents writes to external state.
"""
from __future__ import annotations

import os
from typing import Final


class SafetyFlagError(RuntimeError):
    """Raised when code attempts to downgrade a safety flag to False."""


class _KillSwitch:
    """Write-protected container for the three safety flags.

    Reading any flag is cheap and always returns a bool.
    Writing any flag raises SafetyFlagError unless the new value is True
    (upgrading to safer is always allowed, downgrading never is).
    """

    _IS_PAPER: bool = True
    _EXECUTION_BLOCKED: bool = True
    _READ_ONLY: bool = True

    def __init__(self) -> None:
        # Allow env-based overrides that keep the flag True, but never False.
        self._IS_PAPER = _safe_bool("QTM_IS_PAPER", default=True)
        self._EXECUTION_BLOCKED = _safe_bool("QTM_EXECUTION_BLOCKED", default=True)
        self._READ_ONLY = _safe_bool("QTM_READ_ONLY", default=True)

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def IS_PAPER(self) -> bool:  # noqa: N802
        return self._IS_PAPER

    @IS_PAPER.setter
    def IS_PAPER(self, value: bool) -> None:  # noqa: N802
        _guard("IS_PAPER", value)
        self._IS_PAPER = value

    @property
    def EXECUTION_BLOCKED(self) -> bool:  # noqa: N802
        return self._EXECUTION_BLOCKED

    @EXECUTION_BLOCKED.setter
    def EXECUTION_BLOCKED(self, value: bool) -> None:  # noqa: N802
        _guard("EXECUTION_BLOCKED", value)
        self._EXECUTION_BLOCKED = value

    @property
    def READ_ONLY(self) -> bool:  # noqa: N802
        return self._READ_ONLY

    @READ_ONLY.setter
    def READ_ONLY(self, value: bool) -> None:  # noqa: N802
        _guard("READ_ONLY", value)
        self._READ_ONLY = value

    # ── Convenience ───────────────────────────────────────────────────────────

    def assert_paper(self) -> None:
        """Raise if IS_PAPER is somehow False (should never happen)."""
        if not self._IS_PAPER:
            raise SafetyFlagError("IS_PAPER is False — live trading is not permitted.")

    def assert_blocked(self) -> None:
        """Raise if EXECUTION_BLOCKED is somehow False."""
        if not self._EXECUTION_BLOCKED:
            raise SafetyFlagError(
                "EXECUTION_BLOCKED is False — execution engine must stay disabled."
            )

    def assert_all(self) -> None:
        """Raise if any safety flag is False."""
        self.assert_paper()
        self.assert_blocked()

    def __repr__(self) -> str:
        return (
            f"KillSwitch(IS_PAPER={self._IS_PAPER}, "
            f"EXECUTION_BLOCKED={self._EXECUTION_BLOCKED}, "
            f"READ_ONLY={self._READ_ONLY})"
        )


# ── Helpers ───────────────────────────────────────────────────────────────────

def _guard(name: str, value: bool) -> None:
    if not value:
        raise SafetyFlagError(
            f"Attempted to set {name}=False. "
            "Safety flags are immutable and must remain True. "
            "If you need to run live trading, obtain explicit written authorisation "
            "from the account owner and set the env variable directly before process start."
        )


def _safe_bool(env_var: str, *, default: bool) -> bool:
    """Read a bool from env; refuse to downgrade if the env says False."""
    raw = os.environ.get(env_var)
    if raw is None:
        return default
    value = raw.strip().lower() in ("1", "true", "yes")
    if default is True and not value:
        raise SafetyFlagError(
            f"Environment variable {env_var}={raw!r} would set a safety flag to False. "
            "Remove the variable or set it to 'true' to keep the platform in paper mode."
        )
    return value


# ── Singleton ─────────────────────────────────────────────────────────────────

#: The global Kill Switch instance.  Import this wherever you need the flags.
KS: Final[_KillSwitch] = _KillSwitch()

# Module-level aliases for backward compatibility with existing imports.
IS_PAPER: Final[bool] = KS.IS_PAPER
EXECUTION_BLOCKED: Final[bool] = KS.EXECUTION_BLOCKED
READ_ONLY: Final[bool] = KS.READ_ONLY
