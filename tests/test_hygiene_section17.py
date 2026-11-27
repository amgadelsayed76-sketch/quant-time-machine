"""Tests for Section 17: Project Hygiene.

Covers:
  - QTM-013: .gitignore created with correct entries (.env, data/cache, .venv)
  - QTM-013: setup_git.ps1 helper script exists
  - QTM-018: cache key includes version (_CACHE_VERSION)
  - QTM-018: write() skips a valid non-expired entry (no-overwrite)
  - QTM-018: write(force=True) overwrites an existing valid entry
  - QTM-018: atomic write leaves no .tmp files on success
  - QTM-018: cache_version recorded in meta JSON

IS_PAPER=True  READ_ONLY=True
RC5 — Section 17  |  No orders placed, no broker actions taken.
"""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

IS_PAPER = True
READ_ONLY = True

REPO_ROOT = Path(__file__).parent.parent


# ── QTM-013: .gitignore ───────────────────────────────────────────────────────

def _gitignore_lines() -> list[str]:
    gi = REPO_ROOT / ".gitignore"
    assert gi.exists(), ".gitignore does not exist"
    return gi.read_text(encoding="utf-8").splitlines()


def test_gitignore_exists():
    assert (REPO_ROOT / ".gitignore").exists()


def test_gitignore_excludes_dot_env():
    lines = _gitignore_lines()
    assert any(line.strip() == ".env" for line in lines), (
        ".gitignore must contain exactly '.env' to prevent accidental secret commits"
    )


def test_gitignore_excludes_cache_dir():
    lines = _gitignore_lines()
    assert any("data/cache" in line and not line.strip().startswith("#") for line in lines), (
        ".gitignore must exclude data/cache/ (auto-generated, large, regenerable)"
    )


def test_gitignore_excludes_venv():
    lines = _gitignore_lines()
    assert any(".venv" in line and not line.strip().startswith("#") for line in lines), (
        ".gitignore must exclude .venv/ virtual-environment directory"
    )


def test_gitignore_excludes_pycache():
    lines = _gitignore_lines()
    assert any("__pycache__" in line and not line.strip().startswith("#") for line in lines), (
        ".gitignore must exclude __pycache__/"
    )


def test_gitignore_excludes_egg_info():
    lines = _gitignore_lines()
    assert any("egg-info" in line and not line.strip().startswith("#") for line in lines), (
        ".gitignore must exclude *.egg-info/ directories"
    )


def test_gitignore_excludes_reports():
    lines = _gitignore_lines()
    assert any("reports" in line and not line.strip().startswith("#") for line in lines), (
        ".gitignore must exclude reports/ (auto-generated)"
    )


def test_setup_git_script_exists():
    assert (REPO_ROOT / "setup_git.ps1").exists(), (
        "setup_git.ps1 must exist as a one-time helper for 'git init' once Git is installed"
    )


# ── QTM-018: cache.py ─────────────────────────────────────────────────────────

from quant.data.cache import _cache_key, _CACHE_VERSION, read, write


def _make_df() -> pd.DataFrame:
    return pd.DataFrame({"open": [1.0], "close": [1.0]})


def test_cache_version_constant_exists():
    assert isinstance(_CACHE_VERSION, str) and len(_CACHE_VERSION) >= 1


def test_cache_key_includes_version():
    k1 = _cache_key("NVDA", "1d", "2024-01-01", "2024-12-31", "test")
    # Simulate a bump: patch the module-level constant and derive key again
    import quant.data.cache as cache_mod
    old = cache_mod._CACHE_VERSION
    cache_mod._CACHE_VERSION = old + "_bump"
    try:
        k2 = _cache_key("NVDA", "1d", "2024-01-01", "2024-12-31", "test")
    finally:
        cache_mod._CACHE_VERSION = old
    assert k1 != k2, "bumping _CACHE_VERSION must produce a different cache key"


def test_cache_meta_stores_version(tmp_path):
    """write() stores _CACHE_VERSION in the meta JSON."""
    df = _make_df()
    with patch("quant.data.cache.get_settings") as mock_settings:
        mock_settings.return_value.data_cache_dir = str(tmp_path)
        write(df, "NVDA", "1d", "2024-01-01", "2024-12-31", "test",
              ttl_seconds=3600, force=True)
    meta_files = list(tmp_path.glob("*.meta.json"))
    assert len(meta_files) == 1
    meta = json.loads(meta_files[0].read_text())
    assert "cache_version" in meta, "meta JSON must contain cache_version"
    assert meta["cache_version"] == _CACHE_VERSION


def test_cache_write_skips_valid_entry(tmp_path):
    """write() does NOT overwrite a valid non-expired entry."""
    df1 = pd.DataFrame({"open": [1.0], "close": [1.0]})
    df2 = pd.DataFrame({"open": [999.0], "close": [999.0]})
    with patch("quant.data.cache.get_settings") as mock_settings:
        mock_settings.return_value.data_cache_dir = str(tmp_path)
        # First write
        write(df1, "NVDA", "1d", "2024-01-01", "2024-12-31", "test", ttl_seconds=3600)
        # Second write with different data — should be skipped
        write(df2, "NVDA", "1d", "2024-01-01", "2024-12-31", "test", ttl_seconds=3600)
        # Read back — should still be df1
        result = read("NVDA", "1d", "2024-01-01", "2024-12-31", "test", ttl_seconds=3600)
    assert result is not None
    assert result["open"].iloc[0] == 1.0, (
        "write() must not overwrite a valid entry; second write should have been skipped"
    )


def test_cache_write_force_overwrites(tmp_path):
    """write(force=True) replaces a valid existing entry."""
    df1 = pd.DataFrame({"open": [1.0], "close": [1.0]})
    df2 = pd.DataFrame({"open": [999.0], "close": [999.0]})
    with patch("quant.data.cache.get_settings") as mock_settings:
        mock_settings.return_value.data_cache_dir = str(tmp_path)
        write(df1, "NVDA", "1d", "2024-01-01", "2024-12-31", "test", ttl_seconds=3600)
        write(df2, "NVDA", "1d", "2024-01-01", "2024-12-31", "test",
              ttl_seconds=3600, force=True)
        result = read("NVDA", "1d", "2024-01-01", "2024-12-31", "test", ttl_seconds=3600)
    assert result is not None
    assert result["open"].iloc[0] == 999.0, "write(force=True) must overwrite the existing entry"


def test_cache_expired_entry_is_replaced(tmp_path):
    """write() replaces an entry that it considers expired (ttl_seconds=0 → always expired).

    TTL is a read-time parameter.  When write() is called with ttl_seconds=0 it
    checks the existing entry with ttl=0, which always returns None (always expired),
    so the write proceeds and replaces the old entry.
    """
    df1 = pd.DataFrame({"open": [1.0], "close": [1.0]})
    df2 = pd.DataFrame({"open": [777.0], "close": [777.0]})
    with patch("quant.data.cache.get_settings") as mock_settings:
        mock_settings.return_value.data_cache_dir = str(tmp_path)
        # Write df1 with a long TTL so it appears valid
        write(df1, "NVDA", "1d", "2024-01-01", "2024-12-31", "test", ttl_seconds=3600)
        # Second write with ttl_seconds=0 → skip-check always treats the entry as expired → write proceeds
        write(df2, "NVDA", "1d", "2024-01-01", "2024-12-31", "test", ttl_seconds=0)
        # Read back with a positive TTL — should see df2 (the replacement)
        result = read("NVDA", "1d", "2024-01-01", "2024-12-31", "test", ttl_seconds=3600)
    assert result is not None
    assert result["open"].iloc[0] == 777.0, (
        "write(ttl_seconds=0) must replace an existing entry "
        "because ttl=0 makes the skip-check always see the old entry as expired"
    )


def test_cache_no_tmp_files_after_write(tmp_path):
    """Atomic write leaves no .tmp files behind on success."""
    df = _make_df()
    with patch("quant.data.cache.get_settings") as mock_settings:
        mock_settings.return_value.data_cache_dir = str(tmp_path)
        write(df, "NVDA", "1d", "2024-01-01", "2024-12-31", "test",
              ttl_seconds=3600, force=True)
    tmp_files = list(tmp_path.glob("*.tmp"))
    assert len(tmp_files) == 0, f"Atomic write left behind temp files: {tmp_files}"
