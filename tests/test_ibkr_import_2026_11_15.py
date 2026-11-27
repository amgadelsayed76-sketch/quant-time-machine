"""MP-036 package B: validated import of UAE bars exported from IBKR (nothing is trusted, bad input changes nothing)."""
import datetime as dt
import json
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from quant.data import ibkr_import as I

UAE = ZoneInfo("Asia/Dubai")
NOW = dt.datetime(2026, 11, 30, 10, 0, tzinfo=UAE)               # Monday morning: Friday 27th is complete
MAP = {"EMPOWER": {"ibkr_symbol": "EMPOWER", "contract_id": 792310555, "exchange": "DFM", "currency": "AED"}}


def make_bars(start="2026-10-05", n=25, seed=3, base=1.55):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n)
    close = np.round(base + np.cumsum(rng.normal(0, 0.01, n)), 3)
    open_ = np.round(np.r_[close[0], close[:-1]], 3)
    high = np.round(np.maximum(open_, close) + 0.01, 3)
    low = np.round(np.minimum(open_, close) - 0.01, 3)
    vol = rng.integers(100_000, 900_000, n).astype(float)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=idx)


def to_csv(df, path):
    out = df.copy()
    out.index = out.index.strftime("%Y-%m-%d")
    out.index.name = "timestamp"
    path.write_text(out.to_csv(), encoding="utf-8")
    return path


def run(tmp_path, staging, **kw):
    raw = tmp_path / "raw"
    return I.import_bars("EMPOWER", staging, raw, symbol_map=MAP, now_uae=kw.pop("now_uae", NOW), **kw)


def seed(tmp_path, df):
    res = run(tmp_path, to_csv(df, tmp_path / "s.csv"), seed=True)
    assert res["written"]
    return tmp_path / "raw" / "EMPOWER.csv"


# ── happy paths ──────────────────────────────────────────────────────────────

def test_seed_writes_csv_and_provenance(tmp_path):
    df = make_bars()
    csv = seed(tmp_path, df)
    back = I.read_bars(csv)
    assert len(back) == 25 and back.index[-1] == df.index[-1]
    assert (back["volume"] == df["volume"]).all()                    # exact volumes, not 1.2e+05 style rounding
    prov = json.loads((tmp_path / "raw" / "EMPOWER.provenance.json").read_text(encoding="utf-8"))
    assert prov["source"] == "ibkr" and prov["contract_id"] == 792310555 and prov["exchange"] == "DFM"
    assert prov["delayed_seconds"] == 900 and prov["rows"] == 25 and len(prov["csv_sha256"]) == 64
    assert I.is_external_source(csv) is True
    assert not (tmp_path / "raw" / "_backup").exists()               # nothing to back up on a first import
    assert not list((tmp_path / "raw").glob("*.tmp"))


def test_weekly_append_adds_only_new_rows_and_keeps_a_backup(tmp_path):
    full = make_bars(n=30)
    csv = seed(tmp_path, full.iloc[:25])
    staging = to_csv(full.iloc[20:30], tmp_path / "w.csv")           # 5 old bars + 5 new
    res = run(tmp_path, staging)
    assert res["written"] and res["new_rows"] == 5 and res["overlap_checked"] == 5 and res["rows"] == 30
    assert len(I.read_bars(csv)) == 30
    assert len(list((tmp_path / "raw" / "_backup").glob("EMPOWER.*.csv"))) == 1


def test_rerun_with_the_same_data_changes_nothing(tmp_path):
    full = make_bars(n=25)
    csv = seed(tmp_path, full)
    before = csv.read_bytes()
    res = run(tmp_path, to_csv(full.iloc[15:], tmp_path / "w.csv"))
    assert res["ok"] and res["new_rows"] == 0 and res["written"] is False
    assert csv.read_bytes() == before


# ── rejections: each one leaves the files untouched ──────────────────────────

def assert_rejected(tmp_path, staging, match, **kw):
    csv = tmp_path / "raw" / "EMPOWER.csv"
    before = csv.read_bytes() if csv.exists() else None
    with pytest.raises(I.Rejected, match=match):
        run(tmp_path, staging, **kw)
    assert (csv.read_bytes() if csv.exists() else None) == before


def test_overlap_mismatch_is_rejected(tmp_path):
    full = make_bars(n=30)
    seed(tmp_path, full.iloc[:25])
    bad = full.iloc[20:30].copy()
    bad.iloc[2, bad.columns.get_loc("close")] += 0.01                 # a copy error in an old bar
    bad.iloc[2, bad.columns.get_loc("high")] += 0.01
    assert_rejected(tmp_path, to_csv(bad, tmp_path / "w.csv"), "overlap mismatch")


def test_volume_typo_in_overlap_is_rejected(tmp_path):
    full = make_bars(n=30)
    seed(tmp_path, full.iloc[:25])
    bad = full.iloc[20:30].copy()
    bad.iloc[1, bad.columns.get_loc("volume")] += 1
    assert_rejected(tmp_path, to_csv(bad, tmp_path / "w.csv"), "overlap mismatch.*volume")


def test_no_overlap_is_rejected(tmp_path):
    full = make_bars(n=40)
    seed(tmp_path, full.iloc[:25])
    assert_rejected(tmp_path, to_csv(full.iloc[30:40], tmp_path / "w.csv"), "overlap too small")


def test_first_import_needs_seed_flag(tmp_path):
    with pytest.raises(I.Rejected, match="needs --seed"):
        run(tmp_path, to_csv(make_bars(), tmp_path / "s.csv"))


def test_new_rows_may_not_fill_holes_or_leave_a_gap(tmp_path):
    full = make_bars(n=40)
    base = full.iloc[:25].drop(full.index[10])                       # existing file has a hole at row 10
    seed(tmp_path, base)
    hole_fill = to_csv(full.iloc[10:30], tmp_path / "w.csv")          # re-sends the missing day inside the old range
    assert_rejected(tmp_path, hole_fill, "fill holes")
    tail = full.iloc[20:25]
    far = make_bars(start="2026-11-19", n=2, seed=9)                  # 3+ weeks after the existing last date
    assert_rejected(tmp_path, to_csv(pd.concat([tail, far]), tmp_path / "g.csv"), "gap of")


@pytest.mark.parametrize("mutate,match", [
    (lambda d: d.assign(volume=-1.0), "negative volume"),
    (lambda d: d.assign(low=d["high"] + 1), "violate high/low"),
    (lambda d: d.assign(open=0.0), "non-positive"),
    (lambda d: d.iloc[::-1], "increasing order"),
    (lambda d: pd.concat([d, d.iloc[[3]]]).sort_index(), "duplicate dates"),
])
def test_bad_numbers_and_order_are_rejected(tmp_path, mutate, match):
    with pytest.raises(I.Rejected, match=match):
        run(tmp_path, to_csv(mutate(make_bars()), tmp_path / "s.csv"), seed=True)
    assert not (tmp_path / "raw" / "EMPOWER.csv").exists()


def test_nan_and_weekend_are_rejected(tmp_path):
    df = make_bars()
    holey = df.copy()
    holey.iloc[5, holey.columns.get_loc("close")] = np.nan           # an empty cell in the staging file
    with pytest.raises(I.Rejected, match="NaN"):
        run(tmp_path, to_csv(holey, tmp_path / "s.csv"), seed=True)
    weekend = df.copy()
    weekend.index = weekend.index + pd.Timedelta(days=1)             # Tue->Wed ... Fri->Sat: includes Saturdays
    with pytest.raises(I.Rejected, match="weekend"):
        run(tmp_path, to_csv(weekend, tmp_path / "w.csv"), seed=True)


def test_todays_bar_is_accepted_only_after_the_session(tmp_path):
    df = make_bars(start="2026-11-16", n=5)                           # Mon 16 .. Fri 20
    during = dt.datetime(2026, 11, 20, 12, 0, tzinfo=UAE)
    after = dt.datetime(2026, 11, 20, 15, 40, tzinfo=UAE)
    with pytest.raises(I.Rejected, match="not complete yet"):
        run(tmp_path, to_csv(df, tmp_path / "s.csv"), seed=True, now_uae=during)
    assert run(tmp_path, to_csv(df, tmp_path / "s.csv"), seed=True, now_uae=after)["written"]
    future = make_bars(start="2026-12-01", n=2)
    with pytest.raises(I.Rejected, match="not complete yet"):
        run(tmp_path, to_csv(future, tmp_path / "f.csv"), seed=True)


def test_unlisted_symbol_cannot_be_written(tmp_path):
    with pytest.raises(I.Rejected, match="not listed"):
        I.import_bars("NVDA", to_csv(make_bars(), tmp_path / "s.csv"), tmp_path / "raw", symbol_map=MAP, now_uae=NOW,
                      seed=True)
    assert not (tmp_path / "raw").exists()


# ── reconciliation with IBKR's own weekly / monthly bars ─────────────────────

def aggregate(df, rule):
    g = df.resample(rule, label="left", closed="left")
    out = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                        "close": g["close"].last(), "volume": g["volume"].sum()}).dropna()
    first_day = {k: v.index[0] for k, v in df.groupby(pd.Grouper(freq=rule, label="left", closed="left")) if len(v)}
    out.index = [first_day[k] for k in out.index]                    # a bar is stamped with its first trading day
    return out


def test_reconciliation_passes_when_daily_matches_weekly_and_monthly(tmp_path):
    df = make_bars(start="2026-09-01", n=60)
    wk, mo = aggregate(df, "W-SUN"), aggregate(df, "MS")
    res = run(tmp_path, to_csv(df, tmp_path / "s.csv"), seed=True,
              weekly=to_csv(wk, tmp_path / "wk.csv"), monthly=to_csv(mo, tmp_path / "mo.csv"))
    assert res["written"] and res["reconciliation"]["weekly"].startswith("ok") and res["reconciliation"]["monthly"].startswith("ok")


def test_reconciliation_catches_a_wrong_daily_number(tmp_path):
    df = make_bars(start="2026-09-01", n=60)
    wk, mo = aggregate(df, "W-SUN"), aggregate(df, "MS")             # references from the TRUE data
    typo = df.copy()
    typo.iloc[17, typo.columns.get_loc("volume")] += 5000            # one transcription error in a daily volume
    with pytest.raises(I.Rejected, match="weekly reconciliation failed.*volume"):
        run(tmp_path, to_csv(typo, tmp_path / "s.csv"), seed=True, weekly=to_csv(wk, tmp_path / "wk.csv"))
    with pytest.raises(I.Rejected, match="monthly reconciliation failed"):
        run(tmp_path, to_csv(typo, tmp_path / "s.csv"), seed=True, monthly=to_csv(mo, tmp_path / "mo.csv"))
    high_typo = df.copy()
    high_typo.iloc[30, high_typo.columns.get_loc("high")] += 0.5
    with pytest.raises(I.Rejected, match="reconciliation failed.*high"):
        run(tmp_path, to_csv(high_typo, tmp_path / "s.csv"), seed=True, weekly=to_csv(wk, tmp_path / "wk.csv"))
    assert not (tmp_path / "raw" / "EMPOWER.csv").exists()


# ── bad ticks are flagged, kept and recorded ─────────────────────────────────

def test_outlier_bar_is_kept_flagged_and_recorded(tmp_path):
    df = make_bars()
    day = df.index[8]
    df.loc[day, ["open", "high", "low", "close"]] = [1.56, 24.68, 1.54, 1.54]
    res = run(tmp_path, to_csv(df, tmp_path / "s.csv"), seed=True)
    assert res["written"] and len(res["outlier_bars_flagged"]) == 1 and "x15.82" in res["outlier_bars_flagged"][0]
    kept = I.read_bars(tmp_path / "raw" / "EMPOWER.csv")
    assert kept.loc[day, "high"] == 24.68                            # raw fidelity: not deleted, not clipped
    prov = json.loads((tmp_path / "raw" / "EMPOWER.provenance.json").read_text(encoding="utf-8"))
    assert prov["outlier_bars_flagged"] == res["outlier_bars_flagged"]


# ── CLI and config ───────────────────────────────────────────────────────────

def test_cli_exit_codes_and_output(tmp_path, capsys):
    s = to_csv(make_bars(), tmp_path / "s.csv")
    argv = ["--symbol", "EMPOWER", "--new", str(s), "--raw", str(tmp_path / "raw"), "--now-uae", "2026-11-30 10:00"]
    assert I.main(argv) == 1                                         # no --seed on a first import: rejected
    assert json.loads(capsys.readouterr().out)["rejected"].startswith("no existing file")
    assert not (tmp_path / "raw" / "EMPOWER.csv").exists()
    assert I.main(argv + ["--seed"]) == 0                            # EMPOWER is listed in the real config
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] and out["written"] and (tmp_path / "raw" / "EMPOWER.csv").exists()
    assert I.main(["--symbol", "NVDA", "--new", str(s), "--raw", str(tmp_path / "raw"), "--seed"]) == 1
    assert "not listed" in json.loads(capsys.readouterr().out)["rejected"]
    assert I.main(["--symbol", "EMPOWER", "--new", str(tmp_path / "missing.csv"), "--raw", str(tmp_path / "raw")]) == 1


# ── IBKR's verbatim JSON: arrays are zipped by the tool, partial reference bars are skipped ────────────────────

def ibkr_json(df, hour="06:00:00"):
    return {"chart_step": 86400, "chart_end": "2026-11-27T00:00:00Z", "delayed": 900, "source": "Last",
            "time": [f"{d.date()}T{hour}Z" for d in df.index], "volume": [float(x) for x in df["volume"]],
            "open": list(df["open"]), "close": list(df["close"]), "high": list(df["high"]), "low": list(df["low"])}


def test_read_ibkr_json_zips_arrays_and_converts_to_uae_dates():
    df = make_bars(n=10)
    got, meta = I.read_ibkr_json(ibkr_json(df))
    assert list(got.index) == list(df.index) and got["close"].tolist() == df["close"].tolist()
    assert meta["delayed"] == 900 and meta["chart_end"].startswith("2026-11-27")
    late, _ = I.read_ibkr_json(ibkr_json(df, hour="22:30:00"))        # 22:30Z is already the NEXT day in Dubai
    assert late.index[0] == df.index[0] + pd.Timedelta(days=1)


def test_read_ibkr_json_rejects_ragged_or_incomplete_responses(tmp_path):
    bad = ibkr_json(make_bars(n=10))
    bad["volume"] = bad["volume"][:-1]
    with pytest.raises(I.Rejected, match="differ in length"):
        I.read_ibkr_json(bad)
    with pytest.raises(I.Rejected, match="missing arrays"):
        I.read_ibkr_json({"time": ["2026-11-02T06:00:00Z"]})
    p = tmp_path / "x.json"
    p.write_text("{not json", encoding="utf-8")
    with pytest.raises(I.Rejected, match="cannot read"):
        I.read_ibkr_json(p)


def test_reference_bars_outside_the_daily_range_are_skipped_not_reported(tmp_path):
    df = make_bars(start="2026-09-01", n=60)
    older = make_bars(start="2025-12-01", n=60, seed=8)               # weekly/monthly history IBKR has but daily lacks
    wk = pd.concat([aggregate(older, "W-SUN"), aggregate(df, "W-SUN")])
    wk.loc[wk.index[0], "volume"] += 1                                # even a wrong OLD bar is not our business here
    res = run(tmp_path, to_csv(df, tmp_path / "s.csv"), seed=True, weekly=to_csv(wk, tmp_path / "wk.csv"))
    assert res["written"] and "fully inside the daily range" in res["reconciliation"]["weekly"]


def test_cli_with_ibkr_json_inputs_and_provenance_metadata(tmp_path, capsys):
    df = make_bars(start="2026-09-01", n=60)
    files = {}
    for name, frame in (("d", df), ("w", aggregate(df, "W-SUN")), ("m", aggregate(df, "MS"))):
        files[name] = tmp_path / f"{name}.json"
        files[name].write_text(json.dumps(ibkr_json(frame)), encoding="utf-8")
    argv = ["--symbol", "EMPOWER", "--new-json", str(files["d"]), "--weekly-json", str(files["w"]),
            "--monthly-json", str(files["m"]), "--raw", str(tmp_path / "raw"), "--now-uae", "2026-11-30 10:00", "--seed"]
    assert I.main(argv) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["written"] and out["rows"] == 60 and "ok" in out["reconciliation"]["weekly"]
    prov = json.loads((tmp_path / "raw" / "EMPOWER.provenance.json").read_text(encoding="utf-8"))
    assert prov["delayed_seconds"] == 900 and prov["source_chart_end"].startswith("2026-11-27")
    assert I.main(argv[:-1] + ["--new", "x.csv", "--seed"]) == 1      # both --new and --new-json: refused
    assert "exactly one" in json.loads(capsys.readouterr().out)["rejected"]


# ── the one real source inconsistency seen (ALPHADHAB 2026-11-11: close below low): opt-in repair only ───────────────

def inconsistent_bars():
    df = make_bars(n=25)
    day = df.index[12]
    df.loc[day, ["open", "high", "low", "close"]] = [7.25, 7.25, 7.14, 7.12]   # close 7.12 < low 7.14
    return df, day


def test_inconsistent_source_bar_is_rejected_by_default(tmp_path):
    df, _ = inconsistent_bars()
    with pytest.raises(I.Rejected, match="violate high/low"):
        run(tmp_path, to_csv(df, tmp_path / "s.csv"), seed=True)
    assert not (tmp_path / "raw" / "EMPOWER.csv").exists()


def test_opt_in_repair_widens_the_range_and_records_the_original(tmp_path):
    df, day = inconsistent_bars()
    res = run(tmp_path, to_csv(df, tmp_path / "s.csv"), seed=True, repair_inconsistent_wicks=True)
    assert res["written"] and res["repaired_bars"] == [
        {"date": str(day.date()), "field": "low", "original": 7.14, "repaired_to": 7.12}]
    kept = I.read_bars(tmp_path / "raw" / "EMPOWER.csv")
    assert kept.loc[day, "low"] == 7.12 and kept.loc[day, "close"] == 7.12   # only that one field changed
    prov = json.loads((tmp_path / "raw" / "EMPOWER.provenance.json").read_text(encoding="utf-8"))
    assert prov["repaired_bars_original_values_kept_here"] == res["repaired_bars"]


def test_repair_does_not_touch_valid_bars_and_reconciliation_still_applies(tmp_path):
    clean = make_bars(start="2026-09-01", n=60)
    res = run(tmp_path, to_csv(clean, tmp_path / "s.csv"), seed=True, repair_inconsistent_wicks=True)
    assert res["repaired_bars"] == []                                  # nothing to repair, nothing changed
    df, day = inconsistent_bars()
    wk = aggregate(df, "W-SUN")                                        # references built from the SAME inconsistent data
    wk.loc[wk.index[0], "volume"] += 7                                 # but one reference number is wrong
    with pytest.raises(I.Rejected, match="weekly reconciliation failed"):
        run(tmp_path / "other", to_csv(df, tmp_path / "s2.csv"), seed=True, repair_inconsistent_wicks=True,
            weekly=to_csv(wk, tmp_path / "wk.csv"))


def test_weekly_export_that_re_sends_a_known_repaired_bar_is_accepted_and_the_record_grows_only(tmp_path):
    full = make_bars(n=30)
    day = full.index[22]
    full.loc[day, ["open", "high", "low", "close"]] = [7.25, 7.25, 7.14, 7.12]        # the source keeps this form
    seed(tmp_path, full.iloc[:25]) if False else None                                   # (explicit below)
    res = run(tmp_path, to_csv(full.iloc[:25], tmp_path / "s.csv"), seed=True, repair_inconsistent_wicks=True)
    assert res["repaired_bars"][0]["original"] == 7.14
    # next week: the staging file contains the ORIGINAL inconsistent bar again; no --repair-wicks this time
    res2 = run(tmp_path, to_csv(full.iloc[17:30], tmp_path / "w.csv"))
    assert res2["written"] and res2["new_rows"] == 5 and res2["known_repairs_reapplied"] == res["repaired_bars"]
    prov = json.loads((tmp_path / "raw" / "EMPOWER.provenance.json").read_text(encoding="utf-8"))
    assert prov["repaired_bars_original_values_kept_here"] == res["repaired_bars"]     # still there, not duplicated
    assert I.read_bars(tmp_path / "raw" / "EMPOWER.csv").loc[day, "low"] == 7.12


def test_a_different_inconsistent_bar_is_still_rejected_even_with_known_repairs(tmp_path):
    full = make_bars(n=32)
    d1, d2 = full.index[22], full.index[28]
    full.loc[d1, ["open", "high", "low", "close"]] = [7.25, 7.25, 7.14, 7.12]
    run(tmp_path, to_csv(full.iloc[:25], tmp_path / "s.csv"), seed=True, repair_inconsistent_wicks=True)
    bad = full.copy()
    bad.loc[d2, ["open", "high", "low", "close"]] = [7.3, 7.3, 7.2, 7.15]              # NEW inconsistency (close < low)
    csv = tmp_path / "raw" / "EMPOWER.csv"
    before = csv.read_bytes()
    with pytest.raises(I.Rejected, match="violate high/low"):
        run(tmp_path, to_csv(bad.iloc[17:32], tmp_path / "w.csv"))
    assert csv.read_bytes() == before


def test_real_config_lists_the_three_uae_symbols():
    m = I.load_symbol_map()
    assert {"FERTIGLB", "EMPOWER", "ALPHADHABI"} <= set(m)
    assert m["EMPOWER"]["contract_id"] == 792310555 and m["ALPHADHABI"]["ibkr_symbol"] == "ALPHADHAB"
    assert m["FERTIGLB"]["exchange"] == "ADX" and m["EMPOWER"]["exchange"] == "DFM"
