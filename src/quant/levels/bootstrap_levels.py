"""
Bootstrap levels.json entries from QTM CSV data.

Adds placeholder support/resistance entries for symbols that have CSV data
but no trader-levels entry yet.  Entries are marked source="qtm_bootstrap"
and needs_review=True so the user knows they should be replaced with proper
trader-levels analysis once TradingView Desktop is running.

Usage:
    python -m quant.levels.bootstrap_levels MSFT AAPL META AMD ...
    python -m quant.levels.bootstrap_levels --all   # adds every symbol in data/raw

After running, the symbols appear in levels.json and quat.levels.consensus
will process them (returning "no_consensus" or "agree" based on QTM data).
Run trader-levels on each symbol later to replace with proper reference levels.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from quant.data.local import load_ohlcv_csv
from quant.levels.support_resistance import find_levels
from quant.models.level import LevelKind

ROOT = Path(__file__).resolve().parents[3]           # quant-time-machine root
LEVELS_PATH = ROOT.parent / "trader" / "levels.json"
RAW_DIR = ROOT / "data" / "raw"


def _compute_entry(symbol: str, csv_path: Path) -> dict:
    df = load_ohlcv_csv(csv_path)
    last_price = float(df["close"].iloc[-1])
    last_date = str(df.index[-1].date())

    levels = find_levels(df, lookback=250)
    support = next((lv for lv in levels if lv.kind == LevelKind.SUPPORT), None)
    resistance = next((lv for lv in levels if lv.kind == LevelKind.RESISTANCE), None)

    return {
        "symbol": symbol,
        "price": last_price,
        "price_as_of": last_date,
        "source": "qtm_bootstrap",
        "needs_review": True,
        "note": "Placeholder from QTM CSV data. Replace with trader-levels output when TradingView is running.",
        "support": {"price": float(support.price)} if support else None,
        "resistance": {"price": float(resistance.price)} if resistance else None,
    }


def bootstrap(symbols: list[str], dry_run: bool = False) -> dict:
    if not LEVELS_PATH.exists():
        print(f"[ERROR] levels.json not found at {LEVELS_PATH}", file=sys.stderr)
        return {}

    doc = json.loads(LEVELS_PATH.read_text(encoding="utf-8"))
    syms_dict: dict = doc.setdefault("symbols", {})
    errors: dict[str, str] = doc.setdefault("errors", {})

    added, skipped, failed = [], [], []

    for sym in symbols:
        sym = sym.upper()
        csv = RAW_DIR / f"{sym}.csv"

        if sym in syms_dict and syms_dict[sym].get("source") != "qtm_bootstrap":
            skipped.append(sym)
            continue

        if not csv.exists():
            failed.append(f"{sym}: no CSV in data/raw")
            continue

        try:
            entry = _compute_entry(sym, csv)
            syms_dict[sym] = entry
            added.append(sym)
        except Exception as exc:
            failed.append(f"{sym}: {exc}")

    doc["as_of"] = datetime.now(timezone.utc).isoformat()

    if not dry_run and added:
        LEVELS_PATH.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[OK] levels.json updated: {len(syms_dict)} symbols total")

    return {"added": added, "skipped": skipped, "failed": failed}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[2].strip())
    ap.add_argument("symbols", nargs="*", help="Symbols to add")
    ap.add_argument("--all", action="store_true", help="Add all symbols found in data/raw")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    if args.all:
        symbols = [p.stem for p in RAW_DIR.glob("*.csv") if not p.stem.startswith("_")]
    else:
        symbols = [s.upper() for s in args.symbols]

    if not symbols:
        ap.print_help()
        return 1

    result = bootstrap(symbols, dry_run=args.dry_run)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
