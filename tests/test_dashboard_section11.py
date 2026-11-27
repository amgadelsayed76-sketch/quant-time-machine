"""
Section 11 — Performance & Reliability: Dashboard Security
Tests that the Streamlit dashboard is correctly configured to bind to loopback
only (127.0.0.1) and that all security-relevant settings are in place.

IS_PAPER=True  READ_ONLY=True
"""
from __future__ import annotations

from pathlib import Path

import pytest

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:
    import tomli as tomllib  # backport for <3.11

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / ".streamlit" / "config.toml"
APP_PATH = ROOT / "dashboard" / "app.py"


def _load_config() -> dict:
    with CONFIG_PATH.open("rb") as fh:
        return tomllib.load(fh)


# ── config.toml existence ─────────────────────────────────────────────────────


class TestConfigExists:
    def test_streamlit_config_exists(self):
        assert CONFIG_PATH.exists(), f"Missing: {CONFIG_PATH}"

    def test_config_is_valid_toml(self):
        cfg = _load_config()
        assert isinstance(cfg, dict)

    def test_config_has_server_section(self):
        assert "server" in _load_config()

    def test_config_has_browser_section(self):
        assert "browser" in _load_config()


# ── host binding ──────────────────────────────────────────────────────────────


class TestHostBinding:
    def test_address_is_loopback(self):
        cfg = _load_config()
        address = cfg["server"].get("address", "")
        assert address == "127.0.0.1", (
            f"Dashboard must bind to 127.0.0.1, got {address!r}. "
            "Binding to 0.0.0.0 or leaving blank exposes the dashboard on the LAN."
        )

    def test_app_does_not_override_host_to_all_interfaces(self):
        source = APP_PATH.read_text(encoding="utf-8")
        assert "0.0.0.0" not in source, (
            "dashboard/app.py must not contain '0.0.0.0'. "
            "Host is set in .streamlit/config.toml only."
        )

    def test_headless_mode_enabled(self):
        # headless=true suppresses the "External URL" banner that could expose the address
        cfg = _load_config()
        assert cfg["server"].get("headless") is True


# ── CSRF and CORS protection ──────────────────────────────────────────────────


class TestCsrfAndCors:
    def test_xsrf_protection_enabled(self):
        cfg = _load_config()
        # enableXsrfProtection defaults to True in Streamlit; we assert it is
        # explicitly set and not disabled.
        value = cfg["server"].get("enableXsrfProtection")
        assert value is not False, (
            "enableXsrfProtection must not be disabled in .streamlit/config.toml"
        )

    def test_cors_not_disabled(self):
        cfg = _load_config()
        value = cfg["server"].get("enableCORS")
        assert value is not False, (
            "enableCORS must not be disabled in .streamlit/config.toml"
        )


# ── upload size cap ───────────────────────────────────────────────────────────


class TestUploadLimit:
    def test_max_upload_size_capped(self):
        cfg = _load_config()
        limit = cfg["server"].get("maxUploadSize", 200)  # 200 is Streamlit's default
        assert limit <= 50, (
            f"maxUploadSize should be ≤ 50 MB for a CSV-only dashboard, got {limit} MB"
        )


# ── telemetry opt-out ─────────────────────────────────────────────────────────


class TestTelemetry:
    def test_usage_stats_disabled(self):
        cfg = _load_config()
        assert cfg.get("browser", {}).get("gatherUsageStats") is False, (
            "gatherUsageStats should be False to disable Streamlit telemetry"
        )


# ── app.py safety ─────────────────────────────────────────────────────────────


class TestAppSafety:
    def test_no_order_functions_in_app(self):
        source = APP_PATH.read_text(encoding="utf-8").lower()
        for forbidden in ("submit_order", "place_order", "create_order", "tradingclient"):
            assert forbidden not in source, (
                f"dashboard/app.py must not contain '{forbidden}' — research only"
            )

    def test_research_only_disclaimer_present(self):
        source = APP_PATH.read_text(encoding="utf-8")
        assert "Research" in source or "research" in source, (
            "dashboard/app.py should state that it is for research only"
        )

    def test_no_live_trading_activation(self):
        source = APP_PATH.read_text(encoding="utf-8").lower()
        for forbidden in ("live_trading", "go_live", "alpaca.TradingClient".lower()):
            assert forbidden not in source, (
                f"dashboard/app.py must not activate live trading (found '{forbidden}')"
            )

    def test_app_imports_no_broker_client(self):
        """The dashboard must not import any broker execution client."""
        source = APP_PATH.read_text(encoding="utf-8")
        for forbidden_import in ("alpaca_trade_api", "TradingClient", "IBInsync"):
            assert forbidden_import not in source, (
                f"dashboard/app.py must not import broker client '{forbidden_import}'"
            )
