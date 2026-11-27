"""MP-025 (maintenance 2026-11-15): optional history_start.json trims pre-merger SPAC bars at load time."""
import io
import json

import pandas as pd

from quant.data.local import load_ohlcv_csv

CSV = "timestamp,open,high,low,close,volume\n" + "\n".join(
    "%s,10,10.1,9.9,10,1000" % d for d in pd.bdate_range("2022-08-01", periods=10).strftime("%Y-%m-%d"))


def test_bars_before_start_are_dropped_and_file_is_unchanged(tmp_path):
    f = tmp_path / "QBTS.csv"
    f.write_text(CSV, encoding="utf-8")
    (tmp_path / "history_start.json").write_text(json.dumps({"QBTS": {"start": "2022-08-08"}}), encoding="utf-8")
    df = load_ohlcv_csv(f)
    assert df.index.min() == pd.Timestamp("2022-08-08") and len(df) == 5     # Aug 8, 9, 10, 11, 12
    assert f.read_text(encoding="utf-8") == CSV                       # the raw CSV was not modified


def test_other_symbols_and_missing_file_are_unaffected(tmp_path):
    (tmp_path / "AAA.csv").write_text(CSV, encoding="utf-8")
    assert len(load_ohlcv_csv(tmp_path / "AAA.csv")) == 10            # no json at all
    (tmp_path / "history_start.json").write_text(json.dumps({"QBTS": "2022-08-08"}), encoding="utf-8")
    assert len(load_ohlcv_csv(tmp_path / "AAA.csv")) == 10            # json but another symbol


def test_plain_date_string_entry_and_bad_json_are_tolerated(tmp_path):
    f = tmp_path / "QBTS.csv"
    f.write_text(CSV, encoding="utf-8")
    (tmp_path / "history_start.json").write_text(json.dumps({"QBTS": "2022-08-10"}), encoding="utf-8")
    assert load_ohlcv_csv(f).index.min() == pd.Timestamp("2022-08-10")
    (tmp_path / "history_start.json").write_text("{not json", encoding="utf-8")
    assert len(load_ohlcv_csv(f)) == 10                               # unreadable config never breaks loading


def test_file_like_sources_are_never_trimmed():
    assert len(load_ohlcv_csv(io.StringIO(CSV))) == 10


def test_real_qbts_file_starts_at_the_merger():
    from pathlib import Path
    real = Path(__file__).resolve().parents[1] / "data" / "raw" / "QBTS.csv"
    if not real.exists():
        return
    df = load_ohlcv_csv(real)
    assert df.index.min() >= pd.Timestamp("2022-08-08")
    assert len(df) < 1255 - 150                                       # ~183 shell bars removed
