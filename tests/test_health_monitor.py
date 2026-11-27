"""RC5 Section 3 — Market Data Health Monitor tests."""
from __future__ import annotations

import pytest


class TestProviderHealth:
    def test_enum_values_exist(self):
        from quant.data.health_monitor import ProviderHealth
        for name in ("CONNECTED", "DEGRADED", "DISCONNECTED", "STALE_DATA",
                     "DATA_UNAVAILABLE", "UNKNOWN"):
            assert hasattr(ProviderHealth, name)

    def test_provider_status_to_dict(self):
        from quant.data.health_monitor import ProviderStatus, ProviderHealth
        s = ProviderStatus(name="test", health=ProviderHealth.CONNECTED)
        d = s.to_dict()
        assert d["provider"] == "test"
        assert d["health"] == "CONNECTED"


class TestHealthMonitor:
    def test_massive_and_adx_pre_populated(self):
        from quant.data.health_monitor import MarketDataHealthMonitor, ProviderHealth
        m = MarketDataHealthMonitor()
        massive = m.get_status("massive")
        adx    = m.get_status("adx_mcp")
        assert massive is not None
        assert massive.health == ProviderHealth.DATA_UNAVAILABLE
        assert adx is not None
        assert adx.health == ProviderHealth.DATA_UNAVAILABLE

    def test_probe_all_skip_network(self):
        from quant.data.health_monitor import MarketDataHealthMonitor
        m = MarketDataHealthMonitor()
        statuses = m.probe_all(skip_network=True)
        assert "alpaca" in statuses
        assert "local_csv" in statuses
        assert "massive" in statuses

    def test_report_has_overall_health(self):
        from quant.data.health_monitor import MarketDataHealthMonitor
        m = MarketDataHealthMonitor()
        m.probe_all(skip_network=True)
        report = m.report()
        assert "overall_health" in report
        assert "providers" in report
        assert isinstance(report["providers"], list)
        assert len(report["providers"]) >= 2

    def test_report_overall_not_degraded_by_unavailable_stubs(self):
        """DATA_UNAVAILABLE stubs (massive, adx_mcp) must not degrade overall health."""
        from quant.data.health_monitor import MarketDataHealthMonitor, ProviderHealth
        m = MarketDataHealthMonitor()
        # Only probe without network — massive/adx_mcp are DATA_UNAVAILABLE
        m.probe_all(skip_network=True)
        report = m.report()
        # Overall should be CONNECTED or DEGRADED based on alpaca/csv, not on stubs
        assert report["overall_health"] in (
            ProviderHealth.CONNECTED.value,
            ProviderHealth.DEGRADED.value,
            ProviderHealth.DISCONNECTED.value,  # if ALPACA keys missing on this machine
        )

    def test_singleton_get_monitor(self):
        import quant.data.health_monitor as hm_mod
        hm_mod._monitor = None  # reset
        m1 = hm_mod.get_monitor()
        m2 = hm_mod.get_monitor()
        assert m1 is m2
