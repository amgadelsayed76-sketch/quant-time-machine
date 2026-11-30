"""Tests for the Kill Switch (Phase 2 — safety subsystem)."""
import pytest


def test_kill_switch_defaults_all_true() -> None:
    from quant.safety.kill_switch import KS
    assert KS.IS_PAPER is True
    assert KS.EXECUTION_BLOCKED is True
    assert KS.READ_ONLY is True


def test_safety_flag_error_on_set_false() -> None:
    from quant.safety.kill_switch import KS, SafetyFlagError
    with pytest.raises(SafetyFlagError):
        KS.IS_PAPER = False
    with pytest.raises(SafetyFlagError):
        KS.EXECUTION_BLOCKED = False
    with pytest.raises(SafetyFlagError):
        KS.READ_ONLY = False


def test_setting_true_is_allowed() -> None:
    from quant.safety.kill_switch import KS
    # Setting True on an already-True flag is a no-op, should not raise
    KS.IS_PAPER = True
    KS.EXECUTION_BLOCKED = True
    KS.READ_ONLY = True


def test_assert_paper_does_not_raise() -> None:
    from quant.safety.kill_switch import KS
    KS.assert_paper()   # should not raise


def test_assert_all_does_not_raise() -> None:
    from quant.safety.kill_switch import KS
    KS.assert_all()


def test_module_level_aliases() -> None:
    from quant.safety.kill_switch import IS_PAPER, EXECUTION_BLOCKED, READ_ONLY
    assert IS_PAPER is True
    assert EXECUTION_BLOCKED is True
    assert READ_ONLY is True


def test_package_init_re_exports() -> None:
    from quant.safety import KS, IS_PAPER, EXECUTION_BLOCKED, READ_ONLY, SafetyFlagError
    assert IS_PAPER is True
    assert EXECUTION_BLOCKED is True
    assert READ_ONLY is True
    assert isinstance(KS, object)
    assert issubclass(SafetyFlagError, RuntimeError)


def test_safe_bool_refuses_false_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """_safe_bool must raise SafetyFlagError when an env var would set a flag to False."""
    import importlib
    import sys
    from quant.safety.kill_switch import _safe_bool, SafetyFlagError

    # Simulate env var set to "false" for a default=True flag
    monkeypatch.setenv("QTM_IS_PAPER", "false")
    with pytest.raises(SafetyFlagError):
        _safe_bool("QTM_IS_PAPER", default=True)


def test_repr_contains_flags() -> None:
    from quant.safety.kill_switch import KS
    r = repr(KS)
    assert "IS_PAPER=True" in r
    assert "EXECUTION_BLOCKED=True" in r
    assert "READ_ONLY=True" in r
