"""MP-036 package A (owner-approved ratio 3.0): bad ticks are flagged, never deleted or changed."""
import io
from pathlib import Path

import numpy as np
import pandas as pd

from quant.data import normalizer
from quant.data.local import demo_ohlcv, load_ohlcv_csv
from quant.data.outliers import DEFAULT_RATIO, describe_flags, flag_outlier_bars, mask_outlier_bars, outlier_ratio
from quant.review.measure import data_quality


def _bars(n=30, price=1.55):
    idx = pd.bdate_range("2025-11-03", periods=n)
    close = pd.Series(price + 0.01 * np.sin(np.arange(n)), index=idx)
    return pd.DataFrame({"open": close, "high": close + 0.01, "low": close - 0.01, "close": close,
                         "volume": 1000.0}, index=idx)


def _empower_like():
    df = _bars()
    day = df.index[13]                                  # the 2025-11-20 style bad print
    df.loc[day, ["open", "high", "low", "close"]] = [1.56, 24.68, 1.54, 1.54]
    return df, day


def test_the_empower_bad_print_is_flagged_with_its_ratio():
    df, day = _empower_like()
    flags = flag_outlier_bars(df)
    assert len(flags) == 1 and flags.iloc[0]["timestamp"] == day and flags.iloc[0]["side"] == "high"
    assert abs(flags.iloc[0]["ratio"] - 15.82) < 0.01
    assert "x15.82" in describe_flags(flags)[0]


def test_low_side_bad_print_is_flagged_too():
    df = _bars()
    df.iloc[5, df.columns.get_loc("low")] = 0.2         # a far-too-low wick under a 1.55 body
    flags = flag_outlier_bars(df)
    assert list(flags["side"]) == ["low"] and flags.iloc[0]["ratio"] > 3


def test_ratio_is_adjustable_and_default_is_three():
    assert DEFAULT_RATIO == 3.0 and outlier_ratio() == 3.0        # config/markets.yaml data.outlier_wick_ratio
    df = _bars()
    df.iloc[7, df.columns.get_loc("high")] = 1.55 * 2.5           # a 2.5x wick
    assert len(flag_outlier_bars(df)) == 0
    assert len(flag_outlier_bars(df, ratio=2.0)) == 1


def test_normal_data_is_never_flagged():
    assert flag_outlier_bars(demo_ohlcv("DEMO-A", 750)).empty
    assert flag_outlier_bars(pd.DataFrame()).empty


def test_all_real_raw_csv_files_flag_only_the_known_bad_print():
    # the only flagged bar in the real data is EMPOWER's 2025-11-20 print (IBKR, High 24.68); anything else is new
    known = {"EMPOWER": {"2025-11-20"}}
    raw = Path(__file__).resolve().parents[1] / "data" / "raw"
    for f in sorted(raw.glob("*.csv")):
        flagged = {str(r["timestamp"].date()) for r in load_ohlcv_csv(f).attrs["outlier_bars"]}
        assert flagged <= known.get(f.stem.upper(), set()), (f.name, flagged)


def test_loader_flags_but_keeps_the_bar_untouched(tmp_path):
    df, day = _empower_like()
    f = tmp_path / "EMPOWER.csv"
    df.rename_axis("timestamp").to_csv(f)
    loaded = load_ohlcv_csv(f)
    assert len(loaded) == len(df)                                  # nothing deleted
    assert loaded.loc[day, "high"] == 24.68                        # nothing changed
    assert [r["timestamp"] for r in loaded.attrs["outlier_bars"]] == [day]


def test_normalizer_flags_and_keeps():
    df, day = _empower_like()
    out = normalizer.normalize(df)
    assert len(out) == len(df) and out["high"].max() == 24.68
    assert len(out.attrs["outlier_bars"]) == 1


def test_review_data_quality_counts_and_dates_the_flag():
    df, day = _empower_like()
    q = data_quality({"EMPOWER": df}, df.index[-1] + pd.Timedelta(days=3))["EMPOWER"]
    assert q["outlier_bars"] == 1 and q["outlier_bar_dates"] == [str(day.date())]


def test_mask_is_opt_in_and_returns_a_copy():
    df, day = _empower_like()
    before = df.copy()
    masked = mask_outlier_bars(df)
    assert masked.loc[day, "high"] == 1.56                         # clipped to the body, only when asked
    assert df.equals(before)                                       # the original is untouched
    assert load_ohlcv_csv(io.StringIO(df.rename_axis("timestamp").to_csv())).loc[day, "high"] == 24.68


def test_mask_of_clean_data_changes_nothing():
    df = _bars()
    assert mask_outlier_bars(df).equals(df)
