"""Weekly review job: refresh data -> measure -> compare with last report -> write JSON + markdown.

Run:  python -m quant.review [--refresh] [--today YYYY-MM-DD]
Exit code 1 when a safety/integrity check fails, so a scheduler can alert on it.
Read-only research: no orders, no broker calls.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from quant.backtesting import BacktestConfig
from quant.config import get_monitoring_config, project_root
from quant.data.local import load_ohlcv_csv
from quant.review.compare import compare
from quant.review.measure import run_review
from quant.review.report import render

logger = logging.getLogger(__name__)
CORE_CHECKS = ("monte_carlo_min_paths", "monte_carlo_seed_reproducible",
               "monte_carlo_probabilities_sum_to_one", "monte_carlo_ci_ordered", "no_lookahead")


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else project_root() / p


def load_frames(raw_dir: Path) -> dict[str, pd.DataFrame]:
    frames = {}
    for csv in sorted(raw_dir.glob("*.csv")):
        try:
            frames[csv.stem.upper()] = load_ohlcv_csv(str(csv))
        except ValueError as exc:
            logger.error("skipping %s: %s", csv.name, exc)
    return frames


def find_baseline(reports_dir: Path, today: str) -> dict | None:
    """Most recent saved review dated before `today`."""
    earlier = sorted(p for p in reports_dir.glob("*.json") if p.stem < today)
    return json.loads(earlier[-1].read_text(encoding="utf-8")) if earlier else None


def run_weekly_review(
    today: pd.Timestamp,
    raw_dir: Path,
    reports_dir: Path,
    config: dict,
    refresh: bool = False,
    **review_kwargs,
) -> tuple[dict, dict | None, Path, Path]:
    """Returns (review, comparison, json_path, markdown_path)."""
    # MP-036 (package C): a CSV with a provenance file saying it was exported from IBKR (the UAE symbols) is NEVER
    # re-downloaded from Yahoo - the refresh would try the raw name on Yahoo, could match another company, and
    # would overwrite verified data.
    from quant.data.ibkr_import import is_external_source
    external = sorted(p.stem.upper() for p in raw_dir.glob("*.csv") if is_external_source(p))
    if refresh:
        from quant.data.yahoo import download
        symbols = [p.stem for p in sorted(raw_dir.glob("*.csv")) if p.stem.upper() not in external]
        refreshed = download(symbols, out_dir=raw_dir)
        missed = sorted(set(s.upper() for s in symbols) - set(refreshed))
        if missed:
            logger.warning("refresh failed for %s; using the files already on disk", missed)

    frames = load_frames(raw_dir)
    thresholds = config.get("thresholds", {})
    review = run_review(
        frames, today,
        cfg=BacktestConfig.from_yaml(),
        grids=config.get("walk_forward_grids"),
        expected_adx=config.get("expected_adx_symbols", []),
        max_stale_days=thresholds.get("max_stale_days", 4),
        **review_kwargs,
    )
    review["external_source_symbols"] = external
    baseline = find_baseline(reports_dir, review["date"])
    comparison = compare(review, baseline, thresholds.get("noise_sigma", 2.0)) if baseline else None

    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / f"{review['date']}.json"
    md_path = reports_dir / f"{review['date']}.md"
    json_path.write_text(json.dumps(review, indent=1, default=str), encoding="utf-8")
    md_path.write_text(render(review, comparison, thresholds, review["date"],
                              known_limits=config.get("known_data_limits")), encoding="utf-8")
    return review, comparison, json_path, md_path


def main(argv: list[str] | None = None) -> int:
    config = get_monitoring_config().get("weekly_review", {})
    parser = argparse.ArgumentParser(description="Quant Time Machine weekly review")
    parser.add_argument("--today", default=str(pd.Timestamp.today().date()))
    parser.add_argument("--raw", default=config.get("raw_data_dir", "data/raw"))
    parser.add_argument("--out", default=config.get("reports_dir", "reports/weekly"))
    parser.add_argument("--refresh", action="store_true", default=config.get("refresh_data", False),
                        help="re-download every symbol in the raw data dir first")
    parser.add_argument("--no-refresh", dest="refresh", action="store_false")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")

    review, comparison, json_path, md_path = run_weekly_review(
        pd.Timestamp(args.today), _resolve(args.raw), _resolve(args.out), config, refresh=args.refresh)

    failed = [k for k in CORE_CHECKS if not review["integrity"][k]]
    print(f"report:   {md_path}")
    print(f"baseline: {json_path}")
    print("compared with " + (comparison["baseline_date"] if comparison else "nothing (first report)"))
    print("integrity: " + ("OK" if not failed else "FAILED -> " + ", ".join(failed)))
    return 1 if failed else 0
