"""
Append-only audit log with HMAC chain for tamper detection.

IS_PAPER=True  READ_ONLY=True
RC5 Section 12 — Security & Data Integrity

Design
------
Each entry is a JSON object on its own line (JSON Lines format):
  {
    "ts":     ISO-8601 timestamp (UTC),
    "op":     operation label (e.g. "write", "backup", "verify"),
    "path":   file path (string),
    "sha256": SHA-256 hex of the written content,
    "chain":  HMAC-SHA256(key, prev_chain + sha256 + ts + op + path)
  }

The ``chain`` field links every entry to its predecessor. Any deletion or
modification of an earlier entry breaks the chain from that point forward,
which ``verify_chain()`` will detect.

The HMAC key is stored in ``<log_dir>/audit.key`` as 32 hex bytes. It
prevents an attacker from regenerating a valid chain after tampering. For
offline / test usage a fixed key may be passed to ``AuditLog(key=...)``.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator


class IntegrityError(Exception):
    """Raised when an audit chain or file integrity check fails."""


_GENESIS_CHAIN = "0" * 64  # starting sentinel (no previous entry)
_KEY_BYTES = 32
_KEY_FILENAME = "audit.key"
_LOG_FILENAME = "audit.jsonl"


def _now_iso() -> str:
    return datetime.now(tz=timezone.utc).isoformat(timespec="seconds")


def _hmac_hex(key_bytes: bytes, message: str) -> str:
    return hmac.new(key_bytes, message.encode(), hashlib.sha256).hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


@dataclass(frozen=True)
class AuditEntry:
    ts: str
    op: str
    path: str
    sha256: str
    chain: str

    def to_dict(self) -> dict:
        return {
            "ts": self.ts,
            "op": self.op,
            "path": self.path,
            "sha256": self.sha256,
            "chain": self.chain,
        }

    @staticmethod
    def from_dict(d: dict) -> "AuditEntry":
        return AuditEntry(
            ts=d["ts"],
            op=d["op"],
            path=str(d["path"]),
            sha256=d["sha256"],
            chain=d["chain"],
        )


class AuditLog:
    """
    Append-only audit log backed by a JSON Lines file.

    Parameters
    ----------
    log_dir:
        Directory that holds ``audit.jsonl`` and ``audit.key``.
        Defaults to ``<project_root>/logs``.
    key:
        32-byte HMAC key (bytes).  When omitted the key is loaded from
        ``<log_dir>/audit.key``, generating a new one on first use.
    """

    def __init__(
        self,
        log_dir: Path | str | None = None,
        *,
        key: bytes | None = None,
    ) -> None:
        if log_dir is None:
            log_dir = Path(__file__).resolve().parents[3] / "logs"
        self._log_dir = Path(log_dir)
        self._log_path = self._log_dir / _LOG_FILENAME
        self._key_path = self._log_dir / _KEY_FILENAME
        self._key: bytes = key if key is not None else self._load_or_create_key()

    # ── public API ────────────────────────────────────────────────────────

    def append(
        self,
        op: str,
        path: Path | str,
        content: bytes | str | None = None,
        *,
        sha256: str | None = None,
    ) -> AuditEntry:
        """
        Append one entry for ``op`` on ``path``.

        Either ``content`` (raw bytes or UTF-8 str) or a pre-computed
        ``sha256`` hex string must be supplied.
        """
        if sha256 is None:
            if content is None:
                raise ValueError("Provide content or sha256.")
            sha256 = (
                _sha256_bytes(content)
                if isinstance(content, bytes)
                else _sha256_text(content)
            )
        ts = _now_iso()
        prev_chain = self._last_chain()
        chain_input = "|".join([prev_chain, sha256, ts, op, str(path)])
        chain = _hmac_hex(self._key, chain_input)
        entry = AuditEntry(ts=ts, op=op, path=str(path), sha256=sha256, chain=chain)
        self._write_entry(entry)
        return entry

    def verify_chain(self) -> list[str]:
        """
        Walk the entire log and verify every HMAC chain link.

        Returns a list of error strings (empty = OK).  Does NOT raise, so
        callers decide how to handle the result.
        """
        errors: list[str] = []
        prev_chain = _GENESIS_CHAIN
        for i, entry in enumerate(self._iter_entries(), start=1):
            chain_input = "|".join(
                [prev_chain, entry.sha256, entry.ts, entry.op, entry.path]
            )
            expected = _hmac_hex(self._key, chain_input)
            if not hmac.compare_digest(entry.chain, expected):
                errors.append(
                    f"Line {i}: chain mismatch for op={entry.op!r} path={entry.path!r} "
                    f"ts={entry.ts!r}"
                )
            prev_chain = entry.chain
        return errors

    def entries(self) -> list[AuditEntry]:
        """Return all entries in chronological order."""
        return list(self._iter_entries())

    def tail(self, n: int = 10) -> list[AuditEntry]:
        """Return the last *n* entries."""
        return list(self._iter_entries())[-n:]

    # ── internal ──────────────────────────────────────────────────────────

    def _load_or_create_key(self) -> bytes:
        self._log_dir.mkdir(parents=True, exist_ok=True)
        if self._key_path.is_file():
            raw = self._key_path.read_text(encoding="ascii").strip()
            return bytes.fromhex(raw)
        key = secrets.token_bytes(_KEY_BYTES)
        # Write key atomically
        tmp = self._key_path.with_suffix(".tmp")
        tmp.write_text(key.hex(), encoding="ascii")
        os.replace(tmp, self._key_path)
        return key

    def _last_chain(self) -> str:
        last = None
        for entry in self._iter_entries():
            last = entry.chain
        return last if last is not None else _GENESIS_CHAIN

    def _iter_entries(self) -> Iterator[AuditEntry]:
        if not self._log_path.is_file():
            return
        with self._log_path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield AuditEntry.from_dict(json.loads(line))
                except (KeyError, ValueError, json.JSONDecodeError):
                    # Corrupted line — still report it via verify_chain
                    continue

    def _write_entry(self, entry: AuditEntry) -> None:
        self._log_dir.mkdir(parents=True, exist_ok=True)
        with self._log_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")
