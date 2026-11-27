"""MP-015 (owner's decision 2026-11-15): trader-levels is the reference; the quant engine only raises a
"no_consensus" flag when it disagrees. These tests also prove the quant engine itself is untouched."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant.levels import consensus as C
from quant.levels import support_resistance as SR


def test_agreeing_levels_give_consensus():
    r = C.consensus(100.0, 120.0, 101.0, 119.0, price=110.0)
    assert r["flag"] == "consensus"
    assert r["support"]["status"] == "agree" and r["resistance"]["status"] == "agree"


def test_far_apart_levels_give_no_consensus_with_the_gap():
    r = C.consensus(153.13, 167.85, None, 190.2, price=162.85)        # the NVDA case from the audit
    assert r["flag"] == "no_consensus"
    assert r["support"]["status"] == "reference_only"
    assert r["resistance"]["status"] == "disagree" and abs(r["resistance"]["diff_pct"] - 13.72) < 0.01


def test_quant_only_and_none_cases():
    assert C.consensus(None, None, None, None, 100)["flag"] == "consensus"        # nothing on either side
    r = C.consensus(None, 120.0, 95.0, 120.0, 100)
    assert r["support"]["status"] == "quant_only" and r["flag"] == "no_consensus"  # the reference has no support


def test_tolerance_is_adjustable():
    assert C.consensus(100.0, 120.0, 104.0, 120.0, 110.0, tol=0.03)["flag"] == "no_consensus"
    assert C.consensus(100.0, 120.0, 104.0, 120.0, 110.0, tol=0.05)["flag"] == "consensus"


def _csv(path, n=300, seed=2):
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 1, n))
    idx = pd.bdate_range("2025-01-02", periods=n)
    pd.DataFrame({"timestamp": idx, "open": close, "high": close + 0.5, "low": close - 0.5, "close": close,
                  "volume": 1000.0}).to_csv(path, index=False)


def test_cli_reads_reference_and_flags_unavailable_symbols(tmp_path, capsys):
    raw = tmp_path / "raw"
    raw.mkdir()
    _csv(raw / "AAA.csv")
    levels = tmp_path / "levels.json"
    levels.write_text(json.dumps({"as_of": "2026-11-14T00:00:00+00:00", "symbols": {
        "AAA": {"price": 100.0, "support": {"price": 90.0}, "resistance": {"price": 110.0}, "stale": True},
        "BBB": {"price": 50.0, "support": None, "resistance": None}}}), encoding="utf-8")
    code = C.main(["AAA", "BBB", "ZZZ", "--levels", str(levels), "--raw", str(raw)])
    out = json.loads(capsys.readouterr().out)
    assert code == 0 and out["ok"]
    by = {r["symbol"]: r for r in out["results"]}
    assert by["AAA"]["flag"] in ("consensus", "no_consensus") and by["AAA"]["reference_stale"] is True
    assert by["AAA"]["reference_engine"] == "trader-levels"
    assert by["BBB"]["flag"] == "unavailable" and "data/raw" in by["BBB"]["why"]
    assert by["ZZZ"]["flag"] == "unavailable"


def test_missing_reference_file_is_a_clean_failure(tmp_path, capsys):
    assert C.main(["AAA", "--levels", str(tmp_path / "nope.json")]) == 2
    assert json.loads(capsys.readouterr().out)["ok"] is False


def test_consensus_never_modifies_the_quant_engine_or_the_inputs(tmp_path):
    src = Path(SR.__file__)
    before = hashlib.sha256(src.read_bytes()).hexdigest()
    raw = tmp_path / "raw"
    raw.mkdir()
    _csv(raw / "AAA.csv")
    levels = tmp_path / "levels.json"
    levels.write_text(json.dumps({"symbols": {"AAA": {"price": 100.0, "support": {"price": 90.0},
                                                      "resistance": {"price": 110.0}}}}), encoding="utf-8")
    snap = (levels.read_bytes(), (raw / "AAA.csv").read_bytes())
    C.main(["AAA", "--levels", str(levels), "--raw", str(raw)])
    assert hashlib.sha256(src.read_bytes()).hexdigest() == before
    assert (levels.read_bytes(), (raw / "AAA.csv").read_bytes()) == snap
