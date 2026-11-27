"""
Atomic writes with backup/recovery and safe JSON loading.

IS_PAPER=True  READ_ONLY=True
RC5 Section 12 — Security & Data Integrity

Pattern
-------
1. Compute sha256 of the new content.
2. Write to ``<path>.tmp`` (crash before rename leaves the original intact).
3. If backup=True, copy the current file to ``<path>.bak`` before the rename.
4. ``os.replace(<path>.tmp, path)`` — atomic on POSIX and Windows (same drive).
5. Optionally append one audit entry via ``AuditLog``.

Recovery
--------
``recover_from_backup(path)`` restores ``<path>.bak`` → ``<path>`` when the
main file is missing or cannot be parsed as JSON.

Safe loading
------------
``safe_load_json(path)`` parses a file and raises ``IntegrityError`` if the
file is missing, empty, or not valid JSON.  It never returns partial / corrupt
data silently.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

from .audit import AuditLog, IntegrityError, _sha256_bytes, _sha256_text


# ── helpers ───────────────────────────────────────────────────────────────────


def _default_audit() -> AuditLog:
    return AuditLog()


# ── atomic write ─────────────────────────────────────────────────────────────


def atomic_write_text(
    path: Path | str,
    text: str,
    *,
    backup: bool = True,
    audit: bool = True,
    audit_log: AuditLog | None = None,
    op: str = "write",
) -> str:
    """
    Write *text* to *path* atomically (write→rename).

    Parameters
    ----------
    path:    target file path
    text:    UTF-8 string content to write
    backup:  if True, copy existing file to ``<path>.bak`` before overwriting
    audit:   if True, append an entry to the audit log
    audit_log: an ``AuditLog`` instance; a default one is created when omitted
    op:      audit operation label (default "write")

    Returns the sha256 hex string of the written content.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = text.encode("utf-8")
    sha256 = hashlib.sha256(encoded).hexdigest()
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(text, encoding="utf-8", newline="\n")
        if backup and path.is_file():
            bak = path.with_name(path.name + ".bak")
            shutil.copy2(path, bak)
        os.replace(tmp, path)
    finally:
        if tmp.is_file():
            try:
                tmp.unlink()
            except OSError:
                pass
    if audit:
        log = audit_log if audit_log is not None else _default_audit()
        log.append(op, path, sha256=sha256)
    return sha256


def atomic_write_json(
    path: Path | str,
    data: Any,
    *,
    indent: int | None = 2,
    backup: bool = True,
    audit: bool = True,
    audit_log: AuditLog | None = None,
    op: str = "write",
    default: Any = str,
) -> str:
    """
    Serialise *data* to JSON and write atomically to *path*.

    Returns the sha256 hex string of the written content.
    """
    text = json.dumps(data, indent=indent, ensure_ascii=False, default=default)
    return atomic_write_text(
        path,
        text,
        backup=backup,
        audit=audit,
        audit_log=audit_log,
        op=op,
    )


# ── backup / recovery ─────────────────────────────────────────────────────────


def recover_from_backup(
    path: Path | str,
    *,
    audit: bool = True,
    audit_log: AuditLog | None = None,
) -> bool:
    """
    Attempt to restore ``<path>.bak`` → ``<path>``.

    Returns True when recovery succeeded, False when no backup exists.
    Raises ``IntegrityError`` if the backup itself is not valid JSON (for
    JSON files) or cannot be read.
    """
    path = Path(path)
    bak = path.with_name(path.name + ".bak")
    if not bak.is_file():
        return False
    # Validate backup before restoring
    try:
        raw = bak.read_text(encoding="utf-8")
    except OSError as exc:
        raise IntegrityError(f"Cannot read backup {bak}: {exc}") from exc

    # For JSON files, verify the backup parses
    if path.suffix.lower() == ".json":
        try:
            json.loads(raw)
        except json.JSONDecodeError as exc:
            raise IntegrityError(
                f"Backup {bak} is not valid JSON: {exc}"
            ) from exc

    shutil.copy2(bak, path)
    if audit:
        log = audit_log if audit_log is not None else _default_audit()
        log.append("recover", path, content=raw)
    return True


# ── safe load ─────────────────────────────────────────────────────────────────


def safe_load_json(
    path: Path | str,
    *,
    auto_recover: bool = False,
    audit_log: AuditLog | None = None,
) -> Any:
    """
    Load a JSON file with integrity checks.

    - Raises ``FileNotFoundError`` if the file is missing (and no backup
      exists when *auto_recover* is True).
    - Raises ``IntegrityError`` if the file is empty, cannot be read, or
      contains invalid JSON.
    - Raises ``IntegrityError`` if the file is a directory.
    - Never returns partial or corrupted data.

    When *auto_recover* is True the function attempts ``recover_from_backup``
    before raising on a missing or corrupt main file.
    """
    path = Path(path)

    def _load(p: Path) -> Any:
        if not p.exists():
            raise FileNotFoundError(f"JSON file not found: {p}")
        if p.is_dir():
            raise IntegrityError(f"Path is a directory, not a file: {p}")
        try:
            raw = p.read_text(encoding="utf-8")
        except OSError as exc:
            raise IntegrityError(f"Cannot read {p}: {exc}") from exc
        if not raw.strip():
            raise IntegrityError(f"JSON file is empty: {p}")
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise IntegrityError(
                f"JSON parse error in {p} at line {exc.lineno}: {exc.msg}"
            ) from exc

    if auto_recover and not path.is_file():
        recovered = recover_from_backup(path, audit_log=audit_log)
        if not recovered:
            raise FileNotFoundError(
                f"JSON file not found and no backup available: {path}"
            )

    try:
        return _load(path)
    except (IntegrityError, json.JSONDecodeError) as exc:
        if auto_recover:
            recovered = recover_from_backup(path, audit_log=audit_log)
            if recovered:
                return _load(path)
        raise
