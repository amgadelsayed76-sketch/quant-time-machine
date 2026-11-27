"""
Integrity subsystem for Quant Time Machine.

IS_PAPER=True  READ_ONLY=True
RC5 Section 12 — Security & Data Integrity

Public API:
    audit       — append-only audit log with HMAC chain
    validator   — JSON schema + content validation
    atomic_io   — atomic write with backup/recovery and safe load
"""
from __future__ import annotations

from .audit import AuditLog, AuditEntry, IntegrityError
from .validator import (
    ValidationResult,
    validate_qtm_envelope,
    validate_provenance,
    validate_review_report,
    validate_json_file,
)
from .atomic_io import (
    atomic_write_json,
    atomic_write_text,
    recover_from_backup,
    safe_load_json,
)

__all__ = [
    # audit
    "AuditLog",
    "AuditEntry",
    "IntegrityError",
    # validator
    "ValidationResult",
    "validate_qtm_envelope",
    "validate_provenance",
    "validate_review_report",
    "validate_json_file",
    # atomic_io
    "atomic_write_json",
    "atomic_write_text",
    "recover_from_backup",
    "safe_load_json",
]
