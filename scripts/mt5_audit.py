"""MT5 Connectivity Audit — QTM v1.2.0-dev.

IS_PAPER=True | EXECUTION_BLOCKED=True | READ_ONLY=True

Comprehensive audit of MetaTrader 5 connectivity:
- Environment validation
- Library import
- Terminal detection & launch
- Account connection
- Symbol resolution
- Data quality (tick + OHLCV)
- Multi-timeframe test
- Broker symbol mapping

Usage:
    python scripts/mt5_audit.py
"""
from __future__ import annotations

IS_PAPER = True
EXECUTION_BLOCKED = True
READ_ONLY = True

import os
import sys
import time
import json
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ── Setup path so we can import quant modules ──────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)

# Load .env
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=False)
except ImportError:
    pass

# ── Result tracking ────────────────────────────────────────────────────────────

RESULTS: list[dict[str, Any]] = []

def record(test: str, status: str, detail: str = "", data: Any = None):
    """PASS / FAIL / NOT_TESTED / BLOCKED / INFO."""
    icon = {"PASS": "✅", "FAIL": "❌", "NOT_TESTED": "⬜", "BLOCKED": "🚫", "INFO": "ℹ️"}.get(status, "?")
    RESULTS.append({"test": test, "status": status, "detail": detail, "data": data})
    print(f"  {icon} [{status:12s}] {test}: {detail}")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — Environment
# ══════════════════════════════════════════════════════════════════════════════

def audit_environment():
    print("\n" + "="*70)
    print("SECTION 1 — Environment")
    print("="*70)

    # Python version + arch
    py_ver = sys.version
    arch = "64-bit" if sys.maxsize > 2**32 else "32-bit"
    record("Python Version", "INFO", f"{py_ver} | {arch}")
    if "64" not in arch:
        record("Python Architecture", "FAIL", "MT5 requires 64-bit Python")
    else:
        record("Python Architecture", "PASS", "64-bit ✓")

    # MT5 package installed?
    try:
        import MetaTrader5 as mt5
        record("MT5 Package Import", "PASS", f"version={mt5.__version__}")
        return mt5
    except ImportError as e:
        record("MT5 Package Import", "FAIL", f"ImportError: {e}")
        return None

    # Terminal file
    term_path = r"C:\Program Files\MetaTrader 5\terminal64.exe"
    if Path(term_path).exists():
        record("MT5 Terminal File", "PASS", term_path)
    else:
        record("MT5 Terminal File", "FAIL", f"Not found at {term_path}")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — Connection
# ══════════════════════════════════════════════════════════════════════════════

def audit_connection(mt5):
    print("\n" + "="*70)
    print("SECTION 2 — Connection")
    print("="*70)

    login = int(os.environ.get("MT5_LOGIN", 0))
    password = os.environ.get("MT5_PASSWORD", "")
    server = os.environ.get("MT5_SERVER", "MetaQuotes-Demo")
    enabled = os.environ.get("MT5_ENABLED", "false").lower() == "true"

    record("MT5_ENABLED env var", "PASS" if enabled else "FAIL",
           f"MT5_ENABLED={enabled}")
    record("MT5_LOGIN env var", "PASS" if login else "FAIL",
           f"login={'<set>' if login else '<empty>'}")
    record("MT5_SERVER env var", "PASS", f"server={server}")

    # initialize()
    print(f"\n  → Calling mt5.initialize(login={login}, server={server})...")
    if login and password:
        ok = mt5.initialize(login=login, password=password, server=server)
    else:
        ok = mt5.initialize()

    if ok:
        record("mt5.initialize()", "PASS", "Terminal connected")
    else:
        err = mt5.last_error()
        record("mt5.initialize()", "FAIL", f"Error {err}")
        return False

    # terminal_info()
    try:
        info = mt5.terminal_info()
        if info:
            record("mt5.terminal_info()", "PASS",
                   f"name={info.name} | connected={info.connected} | "
                   f"trade_allowed={info.trade_allowed}")
            if not info.connected:
                record("Broker Server Connected", "FAIL", "terminal not connected to broker")
            else:
                record("Broker Server Connected", "PASS", "connected to broker server")
        else:
            record("mt5.terminal_info()", "FAIL", "returned None")
    except Exception as e:
        record("mt5.terminal_info()", "FAIL", str(e))

    # account_info()
    try:
        acc = mt5.account_info()
        if acc:
            record("mt5.account_info()", "PASS",
                   f"login={acc.login} | server={acc.server} | "
                   f"balance={acc.balance} | currency={acc.currency}")
        else:
            err = mt5.last_error()
            record("mt5.account_info()", "FAIL", f"returned None, error={err}")
    except Exception as e:
        record("mt5.account_info()", "FAIL", str(e))

    # version()
    try:
        ver = mt5.version()
        if ver:
            record("mt5.version()", "PASS",
                   f"build={ver[0]} date={ver[1]} time={ver[2]}")
        else:
            record("mt5.version()", "FAIL", "returned None")
    except Exception as e:
        record("mt5.version()", "FAIL", str(e))

    # symbols_total()
    try:
        total = mt5.symbols_total()
        if total and total > 0:
            record("mt5.symbols_total()", "PASS", f"{total} symbols available")
        else:
            record("mt5.symbols_total()", "FAIL", f"returned {total}")
    except Exception as e:
        record("mt5.symbols_total()", "FAIL", str(e))

    return True


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — Symbol Resolution
# ══════════════════════════════════════════════════════════════════════════════

TARGET_SYMBOLS = [
    "EURUSD", "GBPUSD", "USDJPY", "USDCHF", "USDCAD",
    "AUDUSD", "NZDUSD", "XAUUSD",
    "US30", "NAS100", "SPX500",
    "DXY",
    # UAE stocks
    "EMPOWER", "FERTIGLB", "ALPHADHABI",
]

# Alternative names brokers use
SYMBOL_ALIASES = {
    "US30":  ["US30", "DJ30", "DJIA", "#DJ30", "Wall Street", "US30Cash"],
    "NAS100": ["NAS100", "NASDAQ100", "NDX", "#NDX100", "NAS100Cash", "US100"],
    "SPX500": ["SPX500", "SP500", "US500", "#SP500", "SPX500Cash", "US500Cash"],
    "DXY":   ["DXY", "USDX", "DXY.f", "DOLLARINDEX", "$DXY"],
}

def find_symbol(mt5, wanted: str) -> tuple[str | None, str]:
    """Return (resolved_name, note)."""
    candidates = SYMBOL_ALIASES.get(wanted, [wanted])
    for name in candidates:
        info = mt5.symbol_info(name)
        if info is not None:
            return info.name, f"matched as '{info.name}'"
    # Keyword search
    results = mt5.symbols_get(wanted)
    if results:
        return results[0].name, f"search matched '{results[0].name}'"
    return None, "not found"


def audit_symbols(mt5) -> dict[str, str | None]:
    print("\n" + "="*70)
    print("SECTION 3 — Symbol Resolution")
    print("="*70)

    resolved: dict[str, str | None] = {}
    for sym in TARGET_SYMBOLS:
        name, note = find_symbol(mt5, sym)
        resolved[sym] = name
        if name:
            record(f"Symbol: {sym}", "PASS", note)
        else:
            record(f"Symbol: {sym}", "FAIL", note)

    # Also dump first 20 available symbols for context
    all_syms = mt5.symbols_get()
    if all_syms:
        sample = [s.name for s in all_syms[:30]]
        record("Available Symbols (sample)", "INFO", f"{len(all_syms)} total; first 30: {sample}")

    return resolved


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — Live Tick Data
# ══════════════════════════════════════════════════════════════════════════════

def audit_tick_data(mt5, resolved: dict[str, str | None]):
    print("\n" + "="*70)
    print("SECTION 4 — Live Tick Data")
    print("="*70)

    now_utc = datetime.now(timezone.utc)

    for sym, mt5_name in resolved.items():
        if mt5_name is None:
            record(f"Tick: {sym}", "BLOCKED", "symbol not resolved")
            continue
        try:
            tick = mt5.symbol_info_tick(mt5_name)
            if tick is None:
                record(f"Tick: {sym}", "FAIL", f"symbol_info_tick returned None")
                continue

            tick_time = datetime.fromtimestamp(tick.time, tz=timezone.utc)
            age_sec = (now_utc - tick_time).total_seconds()
            spread = round((tick.ask - tick.bid) if tick.ask and tick.bid else 0, 6)

            if tick.bid <= 0 and tick.ask <= 0:
                record(f"Tick: {sym}", "FAIL",
                       f"bid={tick.bid} ask={tick.ask} — zero prices (market closed?)")
            elif age_sec > 3600:
                record(f"Tick: {sym}", "FAIL",
                       f"bid={tick.bid:.5g} ask={tick.ask:.5g} spread={spread:.5g} "
                       f"age={age_sec/3600:.1f}h — STALE")
            else:
                record(f"Tick: {sym}", "PASS",
                       f"bid={tick.bid:.5g} ask={tick.ask:.5g} spread={spread:.5g} "
                       f"age={age_sec:.0f}s")
        except Exception as e:
            record(f"Tick: {sym}", "FAIL", str(e))


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — Historical OHLCV
# ══════════════════════════════════════════════════════════════════════════════

TF_MAP = {
    "M5":  None,   # filled lazily
    "M15": None,
    "H1":  None,
    "H4":  None,
    "D1":  None,
}

def audit_ohlcv(mt5, resolved: dict[str, str | None]):
    print("\n" + "="*70)
    print("SECTION 5 — Historical OHLCV")
    print("="*70)

    tf_map = {
        "M5":  mt5.TIMEFRAME_M5,
        "M15": mt5.TIMEFRAME_M15,
        "H1":  mt5.TIMEFRAME_H1,
        "H4":  mt5.TIMEFRAME_H4,
        "D1":  mt5.TIMEFRAME_D1,
    }

    test_symbols = ["EURUSD", "USDJPY", "XAUUSD", "NAS100", "SPX500"]

    for sym in test_symbols:
        mt5_name = resolved.get(sym)
        if mt5_name is None:
            record(f"OHLCV: {sym}", "BLOCKED", "symbol not resolved")
            continue

        for tf_name, tf_const in tf_map.items():
            try:
                rates = mt5.copy_rates_from_pos(mt5_name, tf_const, 0, 100)
                if rates is None or len(rates) == 0:
                    record(f"OHLCV: {sym} {tf_name}", "FAIL", "no data returned")
                    continue

                # Validate
                n = len(rates)
                last_bar_time = datetime.fromtimestamp(rates[-1]["time"], tz=timezone.utc)
                now_utc = datetime.now(timezone.utc)
                age_h = (now_utc - last_bar_time).total_seconds() / 3600

                # Check for NaN / zero
                has_zero = any(r["open"] <= 0 or r["close"] <= 0 for r in rates[-5:])
                # Check OHLC integrity
                ohlc_ok = all(r["high"] >= r["low"] and r["high"] >= r["open"]
                              and r["high"] >= r["close"] for r in rates[-5:])

                issues = []
                if has_zero:
                    issues.append("zero prices")
                if not ohlc_ok:
                    issues.append("OHLC integrity fail")

                detail = (f"{n} bars | last={last_bar_time.strftime('%Y-%m-%d %H:%M')}Z "
                          f"age={age_h:.1f}h")
                if issues:
                    record(f"OHLCV: {sym} {tf_name}", "FAIL", detail + " | " + ", ".join(issues))
                else:
                    record(f"OHLCV: {sym} {tf_name}", "PASS", detail)
            except Exception as e:
                record(f"OHLCV: {sym} {tf_name}", "FAIL", str(e))


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — DXY Specific Check
# ══════════════════════════════════════════════════════════════════════════════

def audit_dxy(mt5, resolved: dict[str, str | None]):
    print("\n" + "="*70)
    print("SECTION 6 — DXY / Dollar Index Availability")
    print("="*70)

    dxy_name = resolved.get("DXY")
    if dxy_name:
        record("DXY on MT5", "PASS", f"symbol={dxy_name}")
        # Try to get bars
        try:
            rates = mt5.copy_rates_from_pos(dxy_name, mt5.TIMEFRAME_D1, 0, 10)
            if rates and len(rates) > 0:
                last = rates[-1]
                record("DXY Historical Data", "PASS",
                       f"last D1 close={last['close']:.4f} "
                       f"date={datetime.fromtimestamp(last['time']).strftime('%Y-%m-%d')}")
            else:
                record("DXY Historical Data", "FAIL", "copy_rates returned no data")
        except Exception as e:
            record("DXY Historical Data", "FAIL", str(e))
    else:
        record("DXY on MT5", "FAIL",
               "DXY not found — will need alternative data source for Phase 2")
        record("DXY Alternative", "INFO",
               "Options: (1) Yahoo Finance DX-Y.NYB (2) ICE DXY via stooq.com "
               "(3) Compute from EURUSD/USDJPY/GBPUSD/USDCAD/USDSEK/USDCHF weights")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — Summary
# ══════════════════════════════════════════════════════════════════════════════

def print_summary():
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)

    counts = {"PASS": 0, "FAIL": 0, "NOT_TESTED": 0, "BLOCKED": 0, "INFO": 0}
    for r in RESULTS:
        counts[r["status"]] = counts.get(r["status"], 0) + 1

    for status, n in counts.items():
        icon = {"PASS": "✅", "FAIL": "❌", "NOT_TESTED": "⬜",
                "BLOCKED": "🚫", "INFO": "ℹ️"}.get(status, "?")
        print(f"  {icon} {status:12s}: {n}")

    total = counts["PASS"] + counts["FAIL"] + counts["BLOCKED"] + counts["NOT_TESTED"]
    print(f"\n  Total tests: {total}")
    print(f"  Pass rate: {counts['PASS']}/{total} = "
          f"{counts['PASS']/max(total,1)*100:.0f}%")

    return counts


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "█"*70)
    print("  QTM — MT5 CONNECTIVITY AUDIT")
    print(f"  Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  IS_PAPER={IS_PAPER} | EXECUTION_BLOCKED={EXECUTION_BLOCKED} | READ_ONLY={READ_ONLY}")
    print("█"*70)

    # 1. Environment
    mt5 = audit_environment()
    if mt5 is None:
        print("\n❌ AUDIT BLOCKED — MetaTrader5 package not importable")
        print_summary()
        return

    # 2. Connection
    connected = audit_connection(mt5)
    if not connected:
        print("\n❌ AUDIT BLOCKED — Cannot connect to MT5")
        print_summary()
        mt5.shutdown()
        return

    # 3. Symbol resolution
    resolved = audit_symbols(mt5)

    # 4. Live tick data
    audit_tick_data(mt5, resolved)

    # 5. Historical OHLCV
    audit_ohlcv(mt5, resolved)

    # 6. DXY specific
    audit_dxy(mt5, resolved)

    # Cleanup
    mt5.shutdown()
    record("mt5.shutdown()", "INFO", "Terminal connection closed cleanly")

    # 7. Summary
    counts = print_summary()

    # Save JSON results
    out_path = ROOT / "reports" / "mt5" / "audit_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "counts": counts,
            "results": RESULTS,
        }, f, indent=2, default=str)
    print(f"\n  Results saved to: {out_path}")


if __name__ == "__main__":
    main()
