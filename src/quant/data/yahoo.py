"""Keyless daily history from Yahoo Finance's chart endpoint, saved as CSV in data/raw.

Historical research only (prices are split-adjusted, not dividend-adjusted).
Usage:  python -m quant.data.yahoo NVDA INTC --years 5
"""
from __future__ import annotations

import argparse
import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from quant.config import get_settings
from quant.data.local import OHLCV, validate_ohlcv

logger = logging.getLogger(__name__)

HOSTS = ("https://query2.finance.yahoo.com", "https://query1.finance.yahoo.com")
USER_AGENT = "Mozilla/5.0"
PAUSE_SECONDS = 0.5


def parse_chart(payload: dict, symbol: str) -> pd.DataFrame:
    """Turn a chart-API response into a validated OHLCV frame.

    Bars with missing values (Yahoo sends nulls for some sessions) are dropped
    and counted in the log; nothing is filled in.
    """
    chart = payload.get("chart", {})
    if chart.get("error"):
        raise ValueError(f"{symbol}: {chart['error'].get('description', chart['error'])}")
    results = chart.get("result") or []
    if not results or not results[0].get("timestamp"):
        raise ValueError(f"{symbol}: no price history returned")

    result = results[0]
    quote = result["indicators"]["quote"][0]
    df = pd.DataFrame({col: quote.get(col) for col in OHLCV}, dtype=float)
    df.index = (pd.to_datetime(result["timestamp"], unit="s", utc=True)
                .tz_convert(result.get("meta", {}).get("exchangeTimezoneName", "UTC"))
                .tz_localize(None).normalize())
    df.index.name = "timestamp"

    incomplete = df.isna().any(axis=1)
    if incomplete.any():
        logger.warning("%s: dropped %d bars with missing values", symbol, int(incomplete.sum()))
    df = df[~incomplete]
    df = df[~df.index.duplicated(keep="last")]
    df = validate_ohlcv(df)
    logger.info("%s: %d bars, %s to %s", symbol, len(df), df.index[0].date(), df.index[-1].date())
    return df


def yahoo_ticker(symbol: str) -> str:
    """Yahoo's spelling of a symbol.

    FIX 2026-11-15 (audit MP-004): every '.' used to become '-', so the exchange suffix of 'EMPOWER.AE'
    turned into 'EMPOWER-AE' (404). Only a one-letter class suffix is a share class written with a dash
    on Yahoo (BRK.B -> BRK-B); a suffix of two or more letters (.AE, .AD, .L, .TO) is an exchange and stays.
    """
    s = symbol.strip().upper()
    base, dot, suffix = s.rpartition(".")
    if dot and len(suffix) == 1:
        return f"{base}-{suffix}"
    return s


def fetch_daily(symbol: str, years: int = 5) -> pd.DataFrame:
    """Download daily bars for the last `years` years."""
    ticker = urllib.parse.quote(yahoo_ticker(symbol), safe="-.^=")
    path = f"/v8/finance/chart/{ticker}?range={int(years)}y&interval=1d"
    last_error: Exception | None = None
    for host in HOSTS:
        request = urllib.request.Request(host + path, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                return parse_chart(json.loads(response.read().decode("utf-8")), symbol)
        except urllib.error.HTTPError as exc:
            last_error = exc
            exc.close()
        except urllib.error.URLError as exc:
            last_error = exc
    raise ConnectionError(f"{symbol}: Yahoo request failed ({last_error})")


def download(symbols: list[str], years: int = 5, out_dir: Path | None = None) -> dict[str, Path]:
    """Fetch each symbol and write <SYMBOL>.csv; returns the files written.

    A symbol that fails is logged and skipped — no placeholder file is created.
    """
    out_dir = Path(out_dir or get_settings().raw_data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for symbol in symbols:
        try:
            df = fetch_daily(symbol, years)
        except (ConnectionError, ValueError) as exc:
            logger.error("%s", exc)
            continue
        path = out_dir / f"{symbol.upper()}.csv"
        df.to_csv(path)
        written[symbol.upper()] = path
        time.sleep(PAUSE_SECONDS)
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download daily OHLCV history to data/raw")
    parser.add_argument("symbols", nargs="+")
    parser.add_argument("--years", type=int, default=5)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for sym, file in download(args.symbols, args.years).items():
        print(f"{sym}: {file}")
