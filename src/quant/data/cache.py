"""Parquet-based cache layer with TTL support."""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

from quant.config import get_settings

logger = logging.getLogger(__name__)

# QTM-018 (RC5 Section 17): bump when data-processing logic changes (e.g. new
# normalisation rules, OHLCV fixes) so stale cached frames are never reused.
_CACHE_VERSION = "2"


def _cache_key(symbol: str, timeframe: str, start: str, end: str, source: str) -> str:
    # QTM-018: version is part of the key — a logic change invalidates all old entries
    raw = f"{symbol}|{timeframe}|{start}|{end}|{source}|v{_CACHE_VERSION}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _meta_path(cache_dir: Path, key: str) -> Path:
    return cache_dir / f"{key}.meta.json"


def _data_path(cache_dir: Path, key: str) -> Path:
    return cache_dir / f"{key}.parquet"


def read(
    symbol: str,
    timeframe: str,
    start: str,
    end: str,
    source: str = "unknown",
    ttl_seconds: int = 3600,
) -> Optional[pd.DataFrame]:
    """Return cached DataFrame, or None if missing / expired."""
    settings = get_settings()
    cache_dir = Path(settings.data_cache_dir)
    key = _cache_key(symbol, timeframe, start, end, source)
    meta_path = _meta_path(cache_dir, key)
    data_path = _data_path(cache_dir, key)

    if not meta_path.exists() or not data_path.exists():
        return None

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        saved_at = datetime.fromisoformat(meta["saved_at"])
        age = (datetime.now(timezone.utc) - saved_at).total_seconds()
        # TTL 0 (or less) means "always expired". Comparing only `age > ttl` made it flaky: on Windows a cache file
        # written a few milliseconds ago can have age 0.0 and slip through (2 of 4 full-suite runs failed).
        if ttl_seconds <= 0 or age > ttl_seconds:
            logger.debug("Cache expired for %s %s (age %.0fs)", symbol, timeframe, age)
            return None
        df = pd.read_parquet(data_path)
        logger.debug("Cache HIT %s %s", symbol, timeframe)
        return df
    except Exception as exc:
        logger.warning("Cache read error for key %s: %s", key, exc)
        return None


def write(
    df: pd.DataFrame,
    symbol: str,
    timeframe: str,
    start: str,
    end: str,
    source: str = "unknown",
    *,
    ttl_seconds: int = 3600,
    force: bool = False,
) -> None:
    """Persist a DataFrame to cache.

    QTM-018 (RC5 Section 17) fixes:
    1. No-overwrite: a valid, non-expired entry is preserved unless ``force=True``.
       (data-quality rule: "Never overwrite a valid cache entry.")
    2. Atomic write: data is written to a temp file first and then renamed, so a
       concurrent reader never sees a half-written parquet file.
    """
    # Skip if a valid (non-expired) entry already exists
    if not force and read(symbol, timeframe, start, end, source, ttl_seconds) is not None:
        logger.debug("Cache SKIP %s %s (valid entry exists, use force=True to overwrite)", symbol, timeframe)
        return

    settings = get_settings()
    cache_dir = Path(settings.data_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    key = _cache_key(symbol, timeframe, start, end, source)
    meta = {
        "symbol": symbol,
        "timeframe": timeframe,
        "start": start,
        "end": end,
        "source": source,
        "cache_version": _CACHE_VERSION,
        "rows": len(df),
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }

    # Atomic write: temp → rename so a reader never sees a partial file
    final_data = _data_path(cache_dir, key)
    final_meta = _meta_path(cache_dir, key)
    tmp_data = Path(str(final_data) + ".tmp")
    tmp_meta = Path(str(final_meta) + ".tmp")
    try:
        df.to_parquet(tmp_data, index=True)
        tmp_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        tmp_data.replace(final_data)
        tmp_meta.replace(final_meta)
    except Exception:
        for tmp in (tmp_data, tmp_meta):
            if tmp.exists():
                tmp.unlink(missing_ok=True)
        raise
    logger.debug("Cache WRITE %s %s (%d rows)", symbol, timeframe, len(df))


def invalidate(symbol: str, timeframe: str, start: str, end: str, source: str = "unknown") -> None:
    """Remove a cached entry."""
    settings = get_settings()
    cache_dir = Path(settings.data_cache_dir)
    key = _cache_key(symbol, timeframe, start, end, source)
    for p in (_meta_path(cache_dir, key), _data_path(cache_dir, key)):
        if p.exists():
            p.unlink()
