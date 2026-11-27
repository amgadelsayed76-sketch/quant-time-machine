"""
QTMReader — read-only consumer of Quant Time Machine result files for Buy&Sell agents.

IS_PAPER=True  READ_ONLY=True
Every result carries is_decision_input=false.  This module NEVER writes to disk,
NEVER modifies positions, and NEVER generates buy/sell signals.

RC5 Section 9 — Buy&Sell Integration (Read Only)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ── constants ────────────────────────────────────────────────────────────────

_DEFAULT_RESULTS_DIR = Path(__file__).resolve().parents[3] / "qtm_results"

VALID_RESULT_TYPES: frozenset[str] = frozenset(
    {
        "montecarlo",
        "backtest",
        "regime",
        "risk",
        "smart_money",
        "strategy_validation",
        "technical_analysis",
    }
)

_REQUIRED_ENVELOPE_FIELDS = (
    "schema_version",
    "result_type",
    "symbol",
    "source",
    "as_of",
    "ttl_seconds",
    "is_decision_input",
    "disclaimer",
    "result",
)

_EXPECTED_SOURCE = "quant-time-machine"

# ── data model ───────────────────────────────────────────────────────────────


@dataclass
class QTMResult:
    """Parsed, validated QTM result envelope. is_decision_input is always False."""

    schema_version: str
    result_type: str
    symbol: str
    source: str
    as_of: datetime
    ttl_seconds: int
    seed: int | None
    is_decision_input: bool  # enforced False by validate_envelope
    disclaimer: str
    result: dict[str, Any] = field(default_factory=dict)


# ── reader ───────────────────────────────────────────────────────────────────


class QTMReader:
    """
    READ ONLY.  Never writes to disk.

    Reads ``qtm_results/<result_type>_latest.json`` files, validates the common
    envelope, and returns QTMResult objects to Buy&Sell agents.

    Usage::

        reader = QTMReader()
        mc = reader.read("montecarlo")
        if reader.is_fresh(mc):
            print(mc.result["probability_of_gain"])
    """

    def __init__(self, results_dir: Path | str | None = None) -> None:
        self._dir = Path(results_dir) if results_dir is not None else _DEFAULT_RESULTS_DIR

    # ── public API ───────────────────────────────────────────────────────────

    def read(self, result_type: str) -> QTMResult:
        """Read and validate one result file by type. Raises ValueError on any violation."""
        if result_type not in VALID_RESULT_TYPES:
            raise ValueError(
                f"Unknown result_type {result_type!r}. "
                f"Valid: {sorted(VALID_RESULT_TYPES)}"
            )
        path = self._dir / f"{result_type}_latest.json"
        if not path.exists():
            raise FileNotFoundError(f"QTM result file not found: {path}")
        with path.open(encoding="utf-8") as fh:
            data = json.load(fh)
        self.validate_envelope(data)
        return self._parse(data)

    def read_all(self) -> list[QTMResult]:
        """Read every available result type, skipping missing files silently."""
        results: list[QTMResult] = []
        for rt in sorted(VALID_RESULT_TYPES):
            try:
                results.append(self.read(rt))
            except FileNotFoundError:
                pass
        return results

    def is_fresh(self, result: QTMResult, now: datetime | None = None) -> bool:
        """Return True if the result is still within its TTL window."""
        if now is None:
            now = datetime.now(tz=timezone.utc)
        as_of = result.as_of
        if as_of.tzinfo is None:
            as_of = as_of.replace(tzinfo=timezone.utc)
        age_seconds = (now - as_of).total_seconds()
        return age_seconds <= result.ttl_seconds

    def validate_envelope(self, data: dict[str, Any]) -> None:
        """
        Pure-Python envelope validation (no external libraries).
        Raises ValueError describing every violation found.
        """
        errors: list[str] = []

        # 1. required fields
        for field_name in _REQUIRED_ENVELOPE_FIELDS:
            if field_name not in data:
                errors.append(f"Missing required field: {field_name!r}")

        if errors:
            raise ValueError("QTM envelope validation failed:\n" + "\n".join(errors))

        # 2. is_decision_input must be False — hard guard
        if data.get("is_decision_input") is not False:
            errors.append(
                "is_decision_input must be false. "
                "QTM results are simulation references only."
            )

        # 3. source must match
        if data.get("source") != _EXPECTED_SOURCE:
            errors.append(
                f"source must be {_EXPECTED_SOURCE!r}, "
                f"got {data.get('source')!r}"
            )

        # 4. result_type must be known
        rt = data.get("result_type", "")
        if rt not in VALID_RESULT_TYPES:
            errors.append(
                f"result_type {rt!r} is not in VALID_RESULT_TYPES"
            )

        # 5. ttl_seconds must be a positive integer
        ttl = data.get("ttl_seconds")
        if not isinstance(ttl, int) or ttl <= 0:
            errors.append(f"ttl_seconds must be a positive integer, got {ttl!r}")

        # 6. result must be a dict
        if not isinstance(data.get("result"), dict):
            errors.append("result must be a JSON object")

        if errors:
            raise ValueError("QTM envelope validation failed:\n" + "\n".join(errors))

    # ── internal ─────────────────────────────────────────────────────────────

    @staticmethod
    def _parse(data: dict[str, Any]) -> QTMResult:
        as_of_raw = data["as_of"]
        if isinstance(as_of_raw, str):
            as_of = datetime.fromisoformat(as_of_raw.replace("Z", "+00:00"))
        else:
            as_of = as_of_raw
        return QTMResult(
            schema_version=str(data["schema_version"]),
            result_type=str(data["result_type"]),
            symbol=str(data["symbol"]),
            source=str(data["source"]),
            as_of=as_of,
            ttl_seconds=int(data["ttl_seconds"]),
            seed=data.get("seed"),
            is_decision_input=bool(data["is_decision_input"]),
            disclaimer=str(data["disclaimer"]),
            result=dict(data["result"]),
        )
