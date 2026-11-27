"""
JSON schema and content validation for Quant Time Machine data files.

IS_PAPER=True  READ_ONLY=True
RC5 Section 12 — Security & Data Integrity

Validates QTM result envelopes, provenance files, weekly review reports, and
generic JSON files before they are loaded or processed.  Every validator
returns a ``ValidationResult``; callers decide whether to raise or log.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ValidationResult:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def raise_if_invalid(self, label: str = "") -> None:
        if not self.ok:
            prefix = f"[{label}] " if label else ""
            raise ValueError(prefix + "; ".join(self.errors))


# ── QTM envelope ──────────────────────────────────────────────────────────────

_QTM_REQUIRED = (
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

_QTM_VALID_RESULT_TYPES = frozenset(
    {
        "montecarlo",
        "backtest",
        "regime",
        "risk",
        "smart_money",
        "strategy_validation",
        "technical_analysis",
        "weekly_review",   # produced by render_json()
    }
)

_QTM_EXPECTED_SOURCE = "quant-time-machine"


def validate_qtm_envelope(data: dict[str, Any]) -> ValidationResult:
    """
    Validate a QTM result envelope dict.

    Hard rules (always errors):
    - All required fields present
    - is_decision_input is exactly False
    - source == "quant-time-machine"
    - result_type in known set
    - ttl_seconds is a positive integer
    - result is a dict
    """
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(data, dict):
        return ValidationResult(ok=False, errors=["Root must be a JSON object"])

    # 1. Required fields
    for f in _QTM_REQUIRED:
        if f not in data:
            errors.append(f"Missing required field: {f!r}")

    if errors:
        return ValidationResult(ok=False, errors=errors)

    # 2. is_decision_input — hard guard
    if data.get("is_decision_input") is not False:
        errors.append(
            "is_decision_input must be exactly false (boolean) — "
            "QTM results are simulation references only"
        )

    # 3. source
    if data.get("source") != _QTM_EXPECTED_SOURCE:
        errors.append(
            f"source must be {_QTM_EXPECTED_SOURCE!r}, "
            f"got {data.get('source')!r}"
        )

    # 4. result_type
    rt = data.get("result_type", "")
    if rt not in _QTM_VALID_RESULT_TYPES:
        errors.append(
            f"result_type {rt!r} is not in the known set "
            f"{sorted(_QTM_VALID_RESULT_TYPES)}"
        )

    # 5. ttl_seconds
    ttl = data.get("ttl_seconds")
    if not isinstance(ttl, int) or ttl <= 0:
        errors.append(f"ttl_seconds must be a positive integer, got {ttl!r}")

    # 6. result must be a dict
    if not isinstance(data.get("result"), dict):
        errors.append("result must be a JSON object (dict)")

    # Warnings (non-fatal)
    if not data.get("disclaimer"):
        warnings.append("disclaimer field is empty")

    return ValidationResult(ok=len(errors) == 0, errors=errors, warnings=warnings)


# ── Provenance files ──────────────────────────────────────────────────────────

_PROV_REQUIRED = ("source", "imported_at", "file")


def validate_provenance(data: dict[str, Any]) -> ValidationResult:
    """
    Validate a CSV provenance dict (``*.provenance.json`` files).
    """
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(data, dict):
        return ValidationResult(ok=False, errors=["Root must be a JSON object"])

    for f in _PROV_REQUIRED:
        if f not in data:
            errors.append(f"Missing required provenance field: {f!r}")

    if "sha256" not in data:
        warnings.append("sha256 field missing — cannot verify file integrity")

    return ValidationResult(ok=len(errors) == 0, errors=errors, warnings=warnings)


# ── Weekly review report ──────────────────────────────────────────────────────

_REVIEW_REQUIRED = ("date", "symbols", "integrity")

_INTEGRITY_CHECKS = (
    "monte_carlo_min_paths",
    "monte_carlo_seed_reproducible",
    "monte_carlo_probabilities_sum_to_one",
    "monte_carlo_ci_ordered",
    "no_lookahead",
)


def validate_review_report(data: dict[str, Any]) -> ValidationResult:
    """
    Validate a weekly review report JSON (written by ``runner.py``).
    """
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(data, dict):
        return ValidationResult(ok=False, errors=["Root must be a JSON object"])

    for f in _REVIEW_REQUIRED:
        if f not in data:
            errors.append(f"Missing required review field: {f!r}")

    if "integrity" in data and isinstance(data["integrity"], dict):
        for check in _INTEGRITY_CHECKS:
            if check not in data["integrity"]:
                warnings.append(f"integrity check {check!r} not present")
    elif "integrity" in data:
        errors.append("integrity field must be a dict")

    if "symbols" in data and not isinstance(data["symbols"], list):
        errors.append("symbols field must be a list")

    return ValidationResult(ok=len(errors) == 0, errors=errors, warnings=warnings)


# ── Generic JSON file validation ──────────────────────────────────────────────


def validate_json_file(path: Path | str) -> ValidationResult:
    """
    Parse a JSON file and return a ValidationResult.

    - File must exist and be readable
    - Content must be valid JSON
    - Root must be a dict or list (not a bare scalar)
    - File must not be empty
    """
    path = Path(path)
    errors: list[str] = []
    warnings: list[str] = []

    if not path.exists():
        return ValidationResult(ok=False, errors=[f"File not found: {path}"])

    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        return ValidationResult(ok=False, errors=[f"Cannot read file: {exc}"])

    if not raw.strip():
        return ValidationResult(ok=False, errors=["File is empty"])

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        return ValidationResult(
            ok=False,
            errors=[f"JSON parse error at line {exc.lineno}: {exc.msg}"],
        )

    if not isinstance(data, (dict, list)):
        errors.append(
            f"Root value must be an object or array, got {type(data).__name__!r}"
        )

    if isinstance(data, dict) and len(data) == 0:
        warnings.append("JSON object is empty ({})")

    if isinstance(data, list) and len(data) == 0:
        warnings.append("JSON array is empty ([])")

    return ValidationResult(ok=len(errors) == 0, errors=errors, warnings=warnings)
