"""Support/resistance consensus flag (MP-015, maintenance 2026-11-15, owner's decision).

`trader-levels` (trader/levels.json) is the ONLY reference for decisions. The quant engine's own levels
(`find_levels`) are used here only to say whether the two agree: when they do not, the result is flagged
"no_consensus" so nobody reads the quant levels as a second opinion that overrides the reference.

This module only READS: it never changes `find_levels`, the reference file or any raw data.

Run:  python -m quant.levels.consensus NVDA INTC [--tol 0.03] [--lookback 250]
      (reads <project>/trader/levels.json and data/raw/<SYMBOL>.csv; prints one JSON object)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from quant.data.local import load_ohlcv_csv
from quant.levels.support_resistance import find_levels
from quant.models.level import LevelKind

DEFAULT_TOL = 0.03          # levels within 3 % of the price count as the same level
DEFAULT_LOOKBACK = 250      # bars, the window the audit used for the quant engine


def compare_side(ref: float | None, quant: float | None, price: float, tol: float = DEFAULT_TOL) -> dict:
    """Compare one side (support or resistance). `price` is the reference price used for the tolerance."""
    if ref is None and quant is None:
        return {"status": "none", "reference": None, "quant": None, "diff_pct": None}
    if ref is None:
        return {"status": "quant_only", "reference": None, "quant": quant, "diff_pct": None}
    if quant is None:
        return {"status": "reference_only", "reference": ref, "quant": None, "diff_pct": None}
    diff = abs(ref - quant) / price * 100.0
    return {"status": "agree" if diff <= tol * 100.0 else "disagree",
            "reference": ref, "quant": quant, "diff_pct": round(diff, 2)}


def consensus(ref_support, ref_resistance, quant_support, quant_resistance, price, tol=DEFAULT_TOL) -> dict:
    """"consensus" only when every side that exists agrees; anything else is "no_consensus"."""
    sides = {"support": compare_side(ref_support, quant_support, price, tol),
             "resistance": compare_side(ref_resistance, quant_resistance, price, tol)}
    ok = all(s["status"] in ("agree", "none") for s in sides.values())
    return {"flag": "consensus" if ok else "no_consensus", **sides}


def quant_nearest(df: pd.DataFrame, lookback: int = DEFAULT_LOOKBACK) -> tuple[float | None, float | None]:
    """Nearest support below and resistance above the last close, from the quant engine (read only)."""
    levels = find_levels(df, lookback=lookback)
    sup = next((lv.price for lv in levels if lv.kind == LevelKind.SUPPORT), None)
    res = next((lv.price for lv in levels if lv.kind == LevelKind.RESISTANCE), None)
    return sup, res


def _price_of(entry: dict | None) -> float | None:
    return float(entry["price"]) if isinstance(entry, dict) and entry.get("price") is not None else None


def check_symbol(symbol: str, levels_doc: dict, raw_dir: Path, tol: float, lookback: int) -> dict:
    symbol = symbol.upper()
    ref = (levels_doc.get("symbols") or {}).get(symbol)
    if not isinstance(ref, dict):
        return {"symbol": symbol, "flag": "unavailable", "why": "symbol not in the reference levels file"}
    csv = raw_dir / f"{symbol}.csv"
    if not csv.is_file():
        return {"symbol": symbol, "flag": "unavailable", "why": f"no data/raw/{symbol}.csv for the quant engine"}
    df = load_ohlcv_csv(csv)
    q_sup, q_res = quant_nearest(df, lookback)
    price = float(ref.get("price") or df["close"].iloc[-1])
    out = consensus(_price_of(ref.get("support")), _price_of(ref.get("resistance")), q_sup, q_res, price, tol)
    out.update({"symbol": symbol, "price": price, "reference_engine": "trader-levels",
                "reference_as_of": levels_doc.get("as_of"), "reference_stale": bool(ref.get("stale")),
                "quant_last_bar": str(df.index[-1].date()), "tolerance_pct": tol * 100.0,
                "note": "decide from the trader-levels levels; the quant levels are NOT a second reference"})
    return out


def main(argv=None) -> int:
    root = Path(__file__).resolve().parents[3]                 # quant-time-machine
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("symbols", nargs="+")
    ap.add_argument("--levels", default=str(root.parent / "trader" / "levels.json"))
    ap.add_argument("--raw", default=str(root / "data" / "raw"))
    ap.add_argument("--tol", type=float, default=DEFAULT_TOL)
    ap.add_argument("--lookback", type=int, default=DEFAULT_LOOKBACK)
    args = ap.parse_args(argv)
    try:
        doc = json.loads(Path(args.levels).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": f"cannot read reference levels {args.levels}: {exc}"}))
        return 2
    results = [check_symbol(s, doc, Path(args.raw), args.tol, args.lookback) for s in args.symbols]
    print(json.dumps({"ok": True, "results": results}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
