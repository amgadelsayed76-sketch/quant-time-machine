"""Validated import of UAE daily bars exported from IBKR into data/raw (MP-036, maintenance 2026-11-15).

IBKR's connector is only reachable from a chat / scheduled-task session, so a session writes the bars it read
into a staging CSV (`timestamp,open,high,low,close,volume`, one UAE trading date per row) and THIS tool checks and
merges them. Nothing is trusted: a bad file is rejected, and a rejected file changes nothing on disk.

Rules (every one raises a rejection, exit code 1):
  * symbol must be listed in config/ibkr_symbols.yaml (nothing else can be written)
  * numbers: no NaN, prices > 0, volume >= 0, high >= max(open, close), low <= min(open, close)
  * dates: unique, strictly increasing, Monday-Friday only (UAE market), and no bar that is not complete yet
    (a day's bar is accepted from 15:20 UAE time that day)
  * continuity with the existing file: at least MIN_OVERLAP of its latest bars must be present in the new rows and
    EQUAL (a copy error or a late correction by the source shows up here); new rows must start right after the
    existing last date and may not fill holes; a first import needs --seed
  * optional --weekly / --monthly reference bars (IBKR's own ONE_WEEK / ONE_MONTH bars): the daily rows must
    aggregate to them exactly (first open, max high, min low, last close, SUM of volume)
A bar that looks like a bad tick (quant.data.outliers) is FLAGGED in the provenance file and kept as it is.
On success: backup of the old CSV in data/raw/_backup, atomic write of <SYMBOL>.csv and <SYMBOL>.provenance.json.

Run:  python -m quant.data.ibkr_import --symbol EMPOWER --new data/raw/_staging/EMPOWER.csv [--seed]
          [--weekly ref_w.csv] [--monthly ref_m.csv]
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from quant.data.outliers import describe_flags, flag_outlier_bars

COLUMNS = ["open", "high", "low", "close", "volume"]
MIN_OVERLAP = 3            # latest existing bars that must be re-sent and equal
OVERLAP_CHECK = 8          # how many of the latest existing bars are compared when present in the new rows
PRICE_TOL = 1e-6
MAX_GAP_DAYS = 7           # new rows may start at most this many days after the existing last date
PROVENANCE_SUFFIX = ".provenance.json"
UAE_TZ = "Asia/Dubai"
SESSION_COMPLETE_AT = dt.time(15, 20)    # ADX/DFM close 15:00 UAE; IBKR data is 15 minutes delayed


class Rejected(Exception):
    """The staging data failed a check; nothing was written."""


def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def load_symbol_map(path: Path | None = None) -> dict:
    p = Path(path) if path else project_root() / "config" / "ibkr_symbols.yaml"
    return (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("ibkr_symbols") or {}


# ── reading and validating ────────────────────────────────────────────────────

def read_bars(source, what: str = "staging") -> pd.DataFrame:
    """CSV -> DataFrame indexed by date (naive, midnight), columns open..volume. Raises Rejected on any problem."""
    try:
        df = pd.read_csv(source)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        raise Rejected(f"{what}: cannot read the CSV ({exc})") from exc
    df.columns = [str(c).strip().lower() for c in df.columns]
    time_col = next((c for c in ("timestamp", "date", "datetime", "time") if c in df.columns), None)
    if time_col is None:
        raise Rejected(f"{what}: no time column (timestamp/date)")
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise Rejected(f"{what}: missing columns {missing}")
    try:
        times = pd.to_datetime(df[time_col], utc=False)
    except (ValueError, TypeError) as exc:
        raise Rejected(f"{what}: unreadable dates ({exc})") from exc
    if getattr(times.dt, "tz", None) is not None:
        times = times.dt.tz_localize(None)
    df = df.set_index(times.dt.normalize())[COLUMNS].apply(pd.to_numeric, errors="coerce")
    df.index.name = "timestamp"
    return df


def read_ibkr_json(source, what: str = "IBKR response") -> tuple[pd.DataFrame, dict]:
    """The verbatim JSON of IBKR's get_price_history ({time:[ISO UTC], open:[..], high:[..], low:[..], close:[..],
    volume:[..], delayed, chart_end, ...}) -> (bars indexed by UAE date, metadata). The parallel arrays are zipped
    here, so nobody has to line up six lists by hand. Raises Rejected on any shape problem."""
    try:
        raw = source if isinstance(source, dict) else json.loads(Path(source).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise Rejected(f"{what}: cannot read the JSON ({exc})") from exc
    keys = ["time", "open", "high", "low", "close", "volume"]
    missing = [k for k in keys if not isinstance(raw.get(k), list)]
    if missing:
        raise Rejected(f"{what}: missing arrays {missing}")
    lengths = {k: len(raw[k]) for k in keys}
    if len(set(lengths.values())) != 1 or lengths["time"] == 0:
        raise Rejected(f"{what}: the arrays differ in length or are empty: {lengths}")
    try:
        times = pd.to_datetime(pd.Series(raw["time"]), utc=True).dt.tz_convert(UAE_TZ).dt.tz_localize(None).dt.normalize()
    except (ValueError, TypeError) as exc:
        raise Rejected(f"{what}: unreadable times ({exc})") from exc
    df = pd.DataFrame({k: pd.to_numeric(pd.Series(raw[k]), errors="coerce") for k in COLUMNS})
    df.index = pd.DatetimeIndex(times, name="timestamp")
    meta = {k: raw.get(k) for k in ("delayed", "chart_start", "chart_end", "source", "expires")}
    return df, meta


def repair_wicks(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """OPT-IN (--repair-wicks, never the default): when the source gives a bar whose open/close lies OUTSIDE its own
    high-low range (seen once in IBKR's ALPHADHAB 2026-11-11: close 7.12 below low 7.14 - an auction print that the
    continuous-trading range ignores), widen the high/low to include them. Every change is returned, and recorded in
    the provenance file with the original values, so the repair is never silent."""
    out = df.copy()
    changes: list[dict] = []
    for ts, r in df.iterrows():
        body_hi, body_lo = max(r["open"], r["close"]), min(r["open"], r["close"])
        if r["high"] < body_hi - PRICE_TOL:
            changes.append({"date": str(ts.date()), "field": "high", "original": float(r["high"]), "repaired_to": float(body_hi)})
            out.loc[ts, "high"] = body_hi
        if r["low"] > body_lo + PRICE_TOL:
            changes.append({"date": str(ts.date()), "field": "low", "original": float(r["low"]), "repaired_to": float(body_lo)})
            out.loc[ts, "low"] = body_lo
    return out, changes


def known_repairs(csv_path: Path) -> list[dict]:
    """Repairs recorded in the provenance file of an existing CSV (each with its ORIGINAL source value)."""
    prov = read_provenance(csv_path) or {}
    return list(prov.get("repaired_bars_original_values_kept_here") or [])


def apply_known_repairs(new: pd.DataFrame, repairs: list[dict]) -> tuple[pd.DataFrame, list[dict]]:
    """A later export re-sends bars the source still has in their ORIGINAL (inconsistent) form. For exactly the
    (date, field, original value) triples already recorded and approved in the provenance file, re-apply the same
    repair so the overlap check compares like with like. Nothing else is touched: any other inconsistent bar is
    still rejected."""
    out, applied = new.copy(), []
    for rec in repairs:
        ts = pd.Timestamp(rec["date"])
        if ts in out.index and abs(float(out.loc[ts, rec["field"]]) - float(rec["original"])) <= PRICE_TOL:
            out.loc[ts, rec["field"]] = float(rec["repaired_to"])
            applied.append(rec)
    return out, applied


def validate_bars(df: pd.DataFrame, now_uae: dt.datetime) -> None:
    """`now_uae`: the current time in Asia/Dubai. A bar dated today is accepted only after the session is over
    (SESSION_COMPLETE_AT, i.e. 15:00 close + the 15-minute delay + margin); a later date is never accepted."""
    today = now_uae.date()
    if df.empty:
        raise Rejected("no rows")
    if df.isna().any().any():
        raise Rejected("NaN or non-numeric values in the OHLCV columns")
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        raise Rejected("non-positive price")
    if (df["volume"] < 0).any():
        raise Rejected("negative volume")
    bad = (df["high"] < df[["open", "close"]].max(axis=1) - PRICE_TOL) | (df["low"] > df[["open", "close"]].min(axis=1) + PRICE_TOL)
    if bad.any():
        raise Rejected(f"{int(bad.sum())} bar(s) violate high/low (first at {df.index[bad][0].date()})")
    if df.index.has_duplicates:
        raise Rejected("duplicate dates")
    if not df.index.is_monotonic_increasing:
        raise Rejected("dates are not in increasing order")
    weekend = df.index[df.index.day_of_week >= 5]
    if len(weekend):
        raise Rejected(f"weekend date(s) (UAE market is Mon-Fri): {[str(d.date()) for d in weekend[:3]]}")
    last_ok = today if now_uae.time() >= SESSION_COMPLETE_AT else today - dt.timedelta(days=1)
    late = df.index[df.index.normalize() > pd.Timestamp(last_ok)]
    if len(late):
        raise Rejected(f"bar(s) dated {late[0].date()}: not complete yet at {now_uae:%Y-%m-%d %H:%M} UAE "
                       f"(a day's bar is accepted from {SESSION_COMPLETE_AT:%H:%M} that day)")


def check_continuity(existing: pd.DataFrame | None, new: pd.DataFrame, seed: bool) -> dict:
    """Overlap rule. Returns {'overlap_checked': n, 'new_rows': m}. Raises Rejected."""
    if existing is None or existing.empty:
        if not seed:
            raise Rejected("no existing file for this symbol: a first import needs --seed")
        return {"overlap_checked": 0, "new_rows": len(new)}
    last = existing.index[-1]
    tail = existing.iloc[-OVERLAP_CHECK:]
    common = tail.index.intersection(new.index)
    if len(common) < min(MIN_OVERLAP, len(existing)):
        raise Rejected(f"overlap too small: {len(common)} of the latest {len(tail)} existing bars are in the new rows "
                       f"(need {min(MIN_OVERLAP, len(existing))}) - continuity cannot be verified")
    for ts in common:
        a, b = tail.loc[ts], new.loc[ts]
        for col in COLUMNS:
            tol = 0.0 if col == "volume" else PRICE_TOL
            if abs(float(a[col]) - float(b[col])) > tol:
                raise Rejected(f"overlap mismatch on {ts.date()} {col}: file {a[col]} vs new {b[col]} "
                               "(a copy error, or the source corrected an old bar)")
    inside_range = new.index[(new.index >= existing.index[0]) & (new.index <= last)]
    unknown = [d for d in inside_range if d not in existing.index]
    if unknown:
        raise Rejected(f"new rows fill holes inside the existing range ({unknown[0].date()}...): not allowed")
    fresh = new[new.index > last]
    if len(fresh) and (fresh.index[0] - last).days > MAX_GAP_DAYS:
        raise Rejected(f"gap of {(fresh.index[0] - last).days} days between the existing last bar "
                       f"({last.date()}) and the first new one ({fresh.index[0].date()})")
    return {"overlap_checked": int(len(common)), "new_rows": int(len(fresh))}


# ── reconciliation against IBKR's own weekly / monthly bars ───────────────────

def reconcile(daily: pd.DataFrame, ref: pd.DataFrame, label: str) -> list[str]:
    """Each reference bar starts at its timestamp and runs to the next one. The daily rows inside must aggregate to
    it exactly. The LAST reference bar is checked only when at least one daily row falls in it."""
    problems: list[str] = []
    starts = ref.index.to_numpy()
    first_daily, last_daily = daily.index[0], daily.index[-1]
    for i, (start, r) in enumerate(ref.iterrows()):
        end = starts[i + 1] if i + 1 < len(starts) else None
        # IBKR keeps more weekly/monthly history than daily: a reference bar that begins before the first daily row
        # (partly covered) or after the last one cannot be checked, so it is skipped rather than reported.
        if start < first_daily or start > last_daily:
            continue
        part = daily[(daily.index >= start) & ((daily.index < end) if end is not None else True)]
        if part.empty:
            if end is not None:
                problems.append(f"{label} bar {start.date()}: no daily rows inside")
            continue
        got = {"open": part["open"].iloc[0], "high": part["high"].max(), "low": part["low"].min(),
               "close": part["close"].iloc[-1], "volume": part["volume"].sum()}
        for col in COLUMNS:
            tol = 0.0 if col == "volume" else PRICE_TOL * 10
            if abs(float(got[col]) - float(r[col])) > tol:
                problems.append(f"{label} bar {start.date()} {col}: daily gives {got[col]:g}, IBKR {label} bar {r[col]:g}")
    return problems


# ── writing ───────────────────────────────────────────────────────────────────

def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance_path(csv_path: Path) -> Path:
    return csv_path.with_name(csv_path.stem + PROVENANCE_SUFFIX)


def read_provenance(csv_path: Path) -> dict | None:
    p = provenance_path(Path(csv_path))
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
    except (OSError, ValueError):
        return None


def is_external_source(csv_path: Path) -> bool:
    """True when the CSV carries a provenance file saying it did NOT come from Yahoo (used to skip Yahoo refresh)."""
    prov = read_provenance(csv_path)
    return bool(prov) and str(prov.get("source", "")).lower() not in ("", "yahoo")


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def import_bars(symbol: str, staging_csv, raw_dir: Path, *, seed: bool = False, weekly=None, monthly=None,
                now_uae: dt.datetime | None = None, symbol_map: dict | None = None,
                new_df: pd.DataFrame | None = None, source_meta: dict | None = None,
                repair_inconsistent_wicks: bool = False) -> dict:
    from zoneinfo import ZoneInfo
    symbol = symbol.upper()
    smap = symbol_map if symbol_map is not None else load_symbol_map()
    if symbol not in smap:
        raise Rejected(f"{symbol} is not listed in config/ibkr_symbols.yaml")
    now_uae = now_uae or dt.datetime.now(ZoneInfo(UAE_TZ))
    now = now_uae.astimezone(dt.timezone.utc)
    raw_dir = Path(raw_dir)

    new = new_df if new_df is not None else read_bars(staging_csv, "staging")
    csv_path = raw_dir / f"{symbol}.csv"
    prior_repairs = known_repairs(csv_path)
    new, reapplied = apply_known_repairs(new, prior_repairs)       # only triples already approved and recorded
    repairs: list[dict] = []
    if repair_inconsistent_wicks and not new.isna().any().any():
        new, repairs = repair_wicks(new)
    validate_bars(new, now_uae)

    existing = read_bars(csv_path, "existing file") if csv_path.is_file() else None
    cont = check_continuity(existing, new, seed)

    merged = new if existing is None else pd.concat([existing, new[new.index > existing.index[-1]]])
    validate_bars(merged, now_uae)                                 # the merged file must be valid as a whole

    recon = {}
    for label, ref_src in (("weekly", weekly), ("monthly", monthly)):
        if ref_src is None:
            continue
        ref = ref_src if isinstance(ref_src, pd.DataFrame) else read_bars(ref_src, f"{label} reference")
        problems = reconcile(merged, ref, label)
        if problems:
            raise Rejected(f"{label} reconciliation failed ({len(problems)} problem(s)): " + " | ".join(problems[:4]))
        checked = int(((ref.index >= merged.index[0]) & (ref.index <= merged.index[-1])).sum())
        recon[label] = f"ok ({checked} {label} bars fully inside the daily range matched exactly; {len(ref)} supplied)"

    flags = flag_outlier_bars(merged)
    result = {"symbol": symbol, "ok": True, "new_rows": cont["new_rows"], "overlap_checked": cont["overlap_checked"],
              "rows": int(len(merged)), "first": str(merged.index[0].date()), "last": str(merged.index[-1].date()),
              "reconciliation": recon, "outlier_bars_flagged": describe_flags(flags, 10),
              "repaired_bars": repairs, "known_repairs_reapplied": reapplied, "written": False}
    all_repairs = prior_repairs + [r for r in repairs if r not in prior_repairs]   # the record only ever grows
    if existing is not None and cont["new_rows"] == 0:
        result["note"] = "no new rows: the file is already up to date; nothing was rewritten"
        return result

    raw_dir.mkdir(parents=True, exist_ok=True)
    if csv_path.is_file():
        backup_dir = raw_dir / "_backup"
        backup_dir.mkdir(exist_ok=True)
        (backup_dir / f"{symbol}.{now.strftime('%Y%m%d-%H%M%S')}.csv").write_bytes(csv_path.read_bytes())
    out = merged.copy()
    if (out["volume"] == out["volume"].round()).all():
        out["volume"] = out["volume"].round().astype("int64")       # exact integer volumes, never 1.15e+07
    out.index = out.index.strftime("%Y-%m-%d")
    out.index.name = "timestamp"
    _atomic_write_text(csv_path, out.to_csv())
    meta = smap[symbol]
    prov = {"symbol": symbol, "source": "ibkr", "tool": "get_price_history (daily bars, read-only)",
            "ibkr_symbol": meta.get("ibkr_symbol"), "contract_id": meta.get("contract_id"),
            "exchange": meta.get("exchange"), "currency": meta.get("currency"),
            "delayed_seconds": (source_meta or {}).get("delayed") or 900,
            "source_chart_end": (source_meta or {}).get("chart_end"),
            "exported_at_utc": now.isoformat(timespec="seconds"), "rows": result["rows"],
            "first": result["first"], "last": result["last"], "new_rows_this_import": cont["new_rows"],
            "overlap_bars_verified_equal": cont["overlap_checked"], "reconciliation": recon,
            "outlier_bars_flagged": describe_flags(flags, 10),
            "repaired_bars_original_values_kept_here": all_repairs, "csv_sha256": sha256_of(csv_path),
            "note": "Yahoo refresh is skipped for files with this provenance (data/raw is exported weekly from IBKR)."}
    _atomic_write_text(provenance_path(csv_path), json.dumps(prov, indent=1, ensure_ascii=False) + "\n")
    result["written"] = True
    result["csv_sha256"] = prov["csv_sha256"]
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--symbol", required=True)
    ap.add_argument("--new", help="staging CSV: timestamp,open,high,low,close,volume")
    ap.add_argument("--new-json", help="the verbatim JSON of IBKR's daily get_price_history (instead of --new)")
    ap.add_argument("--weekly-json", help="verbatim JSON of IBKR's ONE_WEEK bars (reference for the reconciliation)")
    ap.add_argument("--monthly-json", help="verbatim JSON of IBKR's ONE_MONTH bars (reference for the reconciliation)")
    ap.add_argument("--raw", default=str(project_root() / "data" / "raw"))
    ap.add_argument("--seed", action="store_true", help="first import for this symbol (no existing file)")
    ap.add_argument("--repair-wicks", action="store_true",
                    help="OPT-IN: widen high/low to include an open/close the source put outside its own range; "
                         "every repaired bar is reported and recorded in the provenance file with its original values")
    ap.add_argument("--weekly")
    ap.add_argument("--monthly")
    ap.add_argument("--now-uae", help='pin the UAE clock for tests, "YYYY-MM-DD HH:MM" (default: real time)')
    a = ap.parse_args(argv)
    try:
        now_uae = None
        if a.now_uae:
            from zoneinfo import ZoneInfo
            now_uae = dt.datetime.fromisoformat(a.now_uae).replace(tzinfo=ZoneInfo(UAE_TZ))
        if bool(a.new) == bool(a.new_json):
            raise Rejected("give exactly one of --new (CSV) or --new-json (IBKR's JSON)")
        new_df, meta = (read_ibkr_json(a.new_json, "daily JSON") if a.new_json else (None, None))
        weekly = read_ibkr_json(a.weekly_json, "weekly JSON")[0] if a.weekly_json else a.weekly
        monthly = read_ibkr_json(a.monthly_json, "monthly JSON")[0] if a.monthly_json else a.monthly
        res = import_bars(a.symbol, a.new, Path(a.raw), seed=a.seed, weekly=weekly, monthly=monthly,
                          now_uae=now_uae, new_df=new_df, source_meta=meta,
                          repair_inconsistent_wicks=a.repair_wicks)
    except Rejected as exc:
        print(json.dumps({"symbol": a.symbol.upper(), "ok": False, "rejected": str(exc), "written": False},
                         ensure_ascii=False, indent=1))
        return 1
    except (ValueError, OSError) as exc:
        print(json.dumps({"symbol": a.symbol.upper(), "ok": False, "error": f"{type(exc).__name__}: {exc}",
                          "written": False}, ensure_ascii=False, indent=1))
        return 2
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
