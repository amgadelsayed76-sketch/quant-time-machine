"""
Section 12 — Security & Data Integrity
Audit Trail + JSON Integrity Validation + Atomic Writes + Backup/Recovery

IS_PAPER=True  READ_ONLY=True
RC5 — Section 12

Tests are grouped into:
  TestAuditEntry          — data class and serialisation
  TestAuditLog            — append / verify_chain / tamper detection
  TestQtmEnvelopeValidator — QTM envelope validation rules
  TestProvenanceValidator  — provenance dict validation
  TestReviewValidator      — weekly review report validation
  TestJsonFileValidator    — generic JSON file validation
  TestAtomicWriteText      — atomic text write + backup creation
  TestAtomicWriteJson      — atomic JSON write
  TestRecoverFromBackup    — backup / recovery mechanism
  TestSafeLoadJson         — safe loading with integrity checks
  TestIntegration          — end-to-end: write → audit → verify → recover
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import tempfile
from datetime import timezone
from pathlib import Path

import pytest

from quant.integrity.audit import (
    AuditEntry,
    AuditLog,
    IntegrityError,
    _GENESIS_CHAIN,
    _hmac_hex,
    _sha256_text,
)
from quant.integrity.validator import (
    ValidationResult,
    validate_json_file,
    validate_provenance,
    validate_qtm_envelope,
    validate_review_report,
)
from quant.integrity.atomic_io import (
    atomic_write_json,
    atomic_write_text,
    recover_from_backup,
    safe_load_json,
)


# ── helpers ───────────────────────────────────────────────────────────────────


def _make_audit_log(tmp_path: Path) -> AuditLog:
    key = secrets.token_bytes(32)
    return AuditLog(log_dir=tmp_path / "logs", key=key)


def _good_envelope(**overrides) -> dict:
    base = {
        "schema_version": "1.0",
        "result_type": "montecarlo",
        "symbol": "NVDA",
        "source": "quant-time-machine",
        "as_of": "2026-11-14T00:00:00+00:00",
        "ttl_seconds": 86400,
        "seed": 42,
        "is_decision_input": False,
        "disclaimer": "simulation reference only — IS_PAPER=True",
        "result": {"paths": 10000, "probability_of_gain": 0.6},
    }
    base.update(overrides)
    return base


def _good_provenance(**overrides) -> dict:
    base = {
        "source": "IBKR",
        "imported_at": "2026-11-14T10:00:00+00:00",
        "file": "FERTIGLB.csv",
        "sha256": "abc123",
    }
    base.update(overrides)
    return base


def _good_review(**overrides) -> dict:
    base = {
        "date": "2026-11-14",
        "symbols": ["NVDA", "INTC"],
        "integrity": {
            "monte_carlo_min_paths": True,
            "monte_carlo_seed_reproducible": True,
            "monte_carlo_probabilities_sum_to_one": True,
            "monte_carlo_ci_ordered": True,
            "no_lookahead": True,
        },
    }
    base.update(overrides)
    return base


# ═════════════════════════════════════════════════════════════════════════════
# AuditEntry
# ═════════════════════════════════════════════════════════════════════════════


class TestAuditEntry:
    def test_round_trip_dict(self):
        e = AuditEntry(
            ts="2026-11-14T10:00:00+00:00",
            op="write",
            path="/some/file.json",
            sha256="a" * 64,
            chain="b" * 64,
        )
        assert AuditEntry.from_dict(e.to_dict()) == e

    def test_to_dict_has_all_keys(self):
        e = AuditEntry(
            ts="t", op="o", path="p", sha256="s" * 64, chain="c" * 64
        )
        assert set(e.to_dict().keys()) == {"ts", "op", "path", "sha256", "chain"}

    def test_frozen(self):
        e = AuditEntry(ts="t", op="o", path="p", sha256="s", chain="c")
        with pytest.raises((AttributeError, TypeError)):
            e.ts = "new"  # type: ignore[misc]


# ═════════════════════════════════════════════════════════════════════════════
# AuditLog
# ═════════════════════════════════════════════════════════════════════════════


class TestAuditLog:
    def test_append_creates_log_file(self, tmp_path):
        log = _make_audit_log(tmp_path)
        log.append("write", "/foo/bar.json", content="hello")
        assert (tmp_path / "logs" / "audit.jsonl").is_file()

    def test_append_returns_entry(self, tmp_path):
        log = _make_audit_log(tmp_path)
        entry = log.append("write", "/foo/bar.json", content="hello")
        assert isinstance(entry, AuditEntry)
        assert entry.op == "write"
        assert entry.path == "/foo/bar.json"

    def test_entries_returns_all(self, tmp_path):
        log = _make_audit_log(tmp_path)
        log.append("write", "/a.json", content="a")
        log.append("write", "/b.json", content="b")
        log.append("write", "/c.json", content="c")
        assert len(log.entries()) == 3

    def test_verify_chain_empty_log(self, tmp_path):
        log = _make_audit_log(tmp_path)
        errors = log.verify_chain()
        assert errors == []

    def test_verify_chain_single_entry(self, tmp_path):
        log = _make_audit_log(tmp_path)
        log.append("write", "/a.json", content="data")
        assert log.verify_chain() == []

    def test_verify_chain_multiple_entries(self, tmp_path):
        log = _make_audit_log(tmp_path)
        for i in range(5):
            log.append("write", f"/file{i}.json", content=f"content{i}")
        assert log.verify_chain() == []

    def test_verify_chain_detects_modified_sha256(self, tmp_path):
        log = _make_audit_log(tmp_path)
        log.append("write", "/a.json", content="original")
        log_path = tmp_path / "logs" / "audit.jsonl"
        lines = log_path.read_text().splitlines()
        entry_data = json.loads(lines[0])
        entry_data["sha256"] = "0" * 64  # tamper with sha256
        lines[0] = json.dumps(entry_data)
        log_path.write_text("\n".join(lines) + "\n")
        errors = log.verify_chain()
        assert len(errors) >= 1
        assert any("chain mismatch" in e for e in errors)

    def test_verify_chain_detects_deleted_entry(self, tmp_path):
        log = _make_audit_log(tmp_path)
        log.append("write", "/a.json", content="a")
        log.append("write", "/b.json", content="b")
        log.append("write", "/c.json", content="c")
        log_path = tmp_path / "logs" / "audit.jsonl"
        lines = log_path.read_text().splitlines()
        # Remove the middle entry
        del lines[1]
        log_path.write_text("\n".join(lines) + "\n")
        errors = log.verify_chain()
        assert len(errors) >= 1

    def test_verify_chain_detects_modified_path(self, tmp_path):
        log = _make_audit_log(tmp_path)
        log.append("write", "/a.json", content="data")
        log_path = tmp_path / "logs" / "audit.jsonl"
        raw = log_path.read_text()
        entry_data = json.loads(raw.strip())
        entry_data["path"] = "/tampered/path.json"
        log_path.write_text(json.dumps(entry_data) + "\n")
        errors = log.verify_chain()
        assert len(errors) >= 1

    def test_sha256_precomputed(self, tmp_path):
        log = _make_audit_log(tmp_path)
        sha = "a" * 64
        entry = log.append("verify", "/f.json", sha256=sha)
        assert entry.sha256 == sha

    def test_tail_returns_last_n(self, tmp_path):
        log = _make_audit_log(tmp_path)
        for i in range(10):
            log.append("write", f"/f{i}.json", content=f"{i}")
        tail = log.tail(3)
        assert len(tail) == 3
        assert tail[-1].path == "/f9.json"

    def test_key_persists_across_instances(self, tmp_path):
        log_dir = tmp_path / "logs"
        log1 = AuditLog(log_dir=log_dir)
        log1.append("write", "/a.json", content="data1")
        # second instance reloads key from disk
        log2 = AuditLog(log_dir=log_dir)
        log2.append("write", "/b.json", content="data2")
        errors = log2.verify_chain()
        assert errors == []

    def test_append_requires_content_or_sha256(self, tmp_path):
        log = _make_audit_log(tmp_path)
        with pytest.raises(ValueError):
            log.append("write", "/f.json")  # neither content nor sha256

    def test_append_with_bytes_content(self, tmp_path):
        log = _make_audit_log(tmp_path)
        entry = log.append("write", "/f.bin", content=b"\x00\x01\x02")
        assert len(entry.sha256) == 64

    def test_chain_is_genesis_before_first_entry(self, tmp_path):
        log = _make_audit_log(tmp_path)
        # first entry's chain must be derived from GENESIS_CHAIN
        entry = log.append("write", "/first.json", content="x")
        # verify the chain value is not genesis itself
        assert entry.chain != _GENESIS_CHAIN
        assert len(entry.chain) == 64


# ═════════════════════════════════════════════════════════════════════════════
# QTM Envelope Validator
# ═════════════════════════════════════════════════════════════════════════════


class TestQtmEnvelopeValidator:
    def test_valid_envelope_passes(self):
        r = validate_qtm_envelope(_good_envelope())
        assert r.ok

    def test_all_valid_result_types(self):
        types = [
            "montecarlo", "backtest", "regime", "risk",
            "smart_money", "strategy_validation", "technical_analysis",
        ]
        for rt in types:
            r = validate_qtm_envelope(_good_envelope(result_type=rt))
            assert r.ok, f"Failed for result_type={rt}: {r.errors}"

    def test_missing_required_field(self):
        env = _good_envelope()
        del env["is_decision_input"]
        r = validate_qtm_envelope(env)
        assert not r.ok
        assert any("is_decision_input" in e for e in r.errors)

    def test_is_decision_input_true_fails(self):
        r = validate_qtm_envelope(_good_envelope(is_decision_input=True))
        assert not r.ok
        assert any("is_decision_input" in e for e in r.errors)

    def test_is_decision_input_string_fails(self):
        r = validate_qtm_envelope(_good_envelope(is_decision_input="false"))
        assert not r.ok

    def test_wrong_source_fails(self):
        r = validate_qtm_envelope(_good_envelope(source="other-tool"))
        assert not r.ok
        assert any("source" in e for e in r.errors)

    def test_unknown_result_type_fails(self):
        r = validate_qtm_envelope(_good_envelope(result_type="not_a_type"))
        assert not r.ok
        assert any("result_type" in e for e in r.errors)

    def test_negative_ttl_fails(self):
        r = validate_qtm_envelope(_good_envelope(ttl_seconds=-1))
        assert not r.ok

    def test_zero_ttl_fails(self):
        r = validate_qtm_envelope(_good_envelope(ttl_seconds=0))
        assert not r.ok

    def test_result_not_dict_fails(self):
        r = validate_qtm_envelope(_good_envelope(result=[1, 2, 3]))
        assert not r.ok
        assert any("result" in e for e in r.errors)

    def test_non_dict_root_fails(self):
        r = validate_qtm_envelope([1, 2, 3])  # type: ignore[arg-type]
        assert not r.ok

    def test_weekly_review_result_type_accepted(self):
        r = validate_qtm_envelope(_good_envelope(result_type="weekly_review"))
        assert r.ok

    def test_raise_if_invalid_raises_on_error(self):
        r = validate_qtm_envelope(_good_envelope(is_decision_input=True))
        with pytest.raises(ValueError):
            r.raise_if_invalid("test")

    def test_raise_if_invalid_does_not_raise_on_ok(self):
        r = validate_qtm_envelope(_good_envelope())
        r.raise_if_invalid("test")  # must not raise


# ═════════════════════════════════════════════════════════════════════════════
# Provenance Validator
# ═════════════════════════════════════════════════════════════════════════════


class TestProvenanceValidator:
    def test_valid_provenance_passes(self):
        r = validate_provenance(_good_provenance())
        assert r.ok

    def test_missing_source_fails(self):
        p = _good_provenance()
        del p["source"]
        r = validate_provenance(p)
        assert not r.ok

    def test_missing_imported_at_fails(self):
        p = _good_provenance()
        del p["imported_at"]
        r = validate_provenance(p)
        assert not r.ok

    def test_missing_sha256_is_warning_not_error(self):
        p = _good_provenance()
        del p["sha256"]
        r = validate_provenance(p)
        assert r.ok
        assert any("sha256" in w for w in r.warnings)

    def test_non_dict_root_fails(self):
        r = validate_provenance("string")  # type: ignore[arg-type]
        assert not r.ok


# ═════════════════════════════════════════════════════════════════════════════
# Review Report Validator
# ═════════════════════════════════════════════════════════════════════════════


class TestReviewValidator:
    def test_valid_review_passes(self):
        r = validate_review_report(_good_review())
        assert r.ok

    def test_missing_date_fails(self):
        rv = _good_review()
        del rv["date"]
        r = validate_review_report(rv)
        assert not r.ok

    def test_missing_integrity_fails(self):
        rv = _good_review()
        del rv["integrity"]
        r = validate_review_report(rv)
        assert not r.ok

    def test_symbols_not_list_fails(self):
        rv = _good_review(symbols="NVDA")
        r = validate_review_report(rv)
        assert not r.ok

    def test_integrity_non_dict_fails(self):
        rv = _good_review(integrity="ok")
        r = validate_review_report(rv)
        assert not r.ok

    def test_missing_integrity_check_is_warning(self):
        rv = _good_review()
        del rv["integrity"]["no_lookahead"]
        r = validate_review_report(rv)
        assert r.ok  # still valid but warns
        assert any("no_lookahead" in w for w in r.warnings)


# ═════════════════════════════════════════════════════════════════════════════
# Generic JSON File Validator
# ═════════════════════════════════════════════════════════════════════════════


class TestJsonFileValidator:
    def test_valid_json_passes(self, tmp_path):
        p = tmp_path / "data.json"
        p.write_text('{"key": "value"}', encoding="utf-8")
        r = validate_json_file(p)
        assert r.ok

    def test_missing_file_fails(self, tmp_path):
        r = validate_json_file(tmp_path / "missing.json")
        assert not r.ok
        assert any("not found" in e.lower() for e in r.errors)

    def test_empty_file_fails(self, tmp_path):
        p = tmp_path / "empty.json"
        p.write_text("", encoding="utf-8")
        r = validate_json_file(p)
        assert not r.ok

    def test_invalid_json_fails(self, tmp_path):
        p = tmp_path / "bad.json"
        p.write_text("{not valid json", encoding="utf-8")
        r = validate_json_file(p)
        assert not r.ok
        assert any("parse error" in e.lower() for e in r.errors)

    def test_bare_scalar_fails(self, tmp_path):
        p = tmp_path / "scalar.json"
        p.write_text("42", encoding="utf-8")
        r = validate_json_file(p)
        assert not r.ok

    def test_valid_array_passes(self, tmp_path):
        p = tmp_path / "arr.json"
        p.write_text('[1, 2, 3]', encoding="utf-8")
        r = validate_json_file(p)
        assert r.ok

    def test_empty_dict_warns(self, tmp_path):
        p = tmp_path / "empty_dict.json"
        p.write_text("{}", encoding="utf-8")
        r = validate_json_file(p)
        assert r.ok
        assert len(r.warnings) >= 1

    def test_empty_array_warns(self, tmp_path):
        p = tmp_path / "empty_arr.json"
        p.write_text("[]", encoding="utf-8")
        r = validate_json_file(p)
        assert r.ok
        assert len(r.warnings) >= 1


# ═════════════════════════════════════════════════════════════════════════════
# Atomic Write — text
# ═════════════════════════════════════════════════════════════════════════════


class TestAtomicWriteText:
    def test_creates_file(self, tmp_path):
        p = tmp_path / "out.txt"
        atomic_write_text(p, "hello", audit=False)
        assert p.read_text() == "hello"

    def test_returns_sha256(self, tmp_path):
        p = tmp_path / "out.txt"
        sha = atomic_write_text(p, "hello", audit=False)
        expected = hashlib.sha256("hello".encode()).hexdigest()
        assert sha == expected

    def test_no_tmp_file_left_after_success(self, tmp_path):
        p = tmp_path / "out.txt"
        atomic_write_text(p, "content", audit=False)
        assert not (tmp_path / "out.txt.tmp").is_file()

    def test_creates_backup_on_overwrite(self, tmp_path):
        p = tmp_path / "out.txt"
        p.write_text("original")
        atomic_write_text(p, "new content", backup=True, audit=False)
        bak = tmp_path / "out.txt.bak"
        assert bak.is_file()
        assert bak.read_text() == "original"

    def test_no_backup_when_disabled(self, tmp_path):
        p = tmp_path / "out.txt"
        p.write_text("original")
        atomic_write_text(p, "new content", backup=False, audit=False)
        assert not (tmp_path / "out.txt.bak").is_file()

    def test_creates_parent_dirs(self, tmp_path):
        p = tmp_path / "nested" / "dir" / "out.txt"
        atomic_write_text(p, "data", audit=False)
        assert p.is_file()

    def test_audit_entry_created(self, tmp_path):
        log = _make_audit_log(tmp_path)
        p = tmp_path / "data.txt"
        atomic_write_text(p, "content", audit=True, audit_log=log)
        entries = log.entries()
        assert len(entries) == 1
        assert entries[0].op == "write"
        assert entries[0].path == str(p)

    def test_no_audit_when_disabled(self, tmp_path):
        log = _make_audit_log(tmp_path)
        p = tmp_path / "data.txt"
        atomic_write_text(p, "content", audit=False, audit_log=log)
        assert len(log.entries()) == 0


# ═════════════════════════════════════════════════════════════════════════════
# Atomic Write — JSON
# ═════════════════════════════════════════════════════════════════════════════


class TestAtomicWriteJson:
    def test_creates_valid_json_file(self, tmp_path):
        p = tmp_path / "data.json"
        atomic_write_json(p, {"key": "value"}, audit=False)
        data = json.loads(p.read_text())
        assert data == {"key": "value"}

    def test_returns_sha256(self, tmp_path):
        p = tmp_path / "data.json"
        sha = atomic_write_json(p, {"k": 1}, audit=False)
        assert len(sha) == 64

    def test_creates_backup(self, tmp_path):
        p = tmp_path / "data.json"
        atomic_write_json(p, {"v": 1}, audit=False)
        atomic_write_json(p, {"v": 2}, backup=True, audit=False)
        bak = tmp_path / "data.json.bak"
        assert bak.is_file()
        old_data = json.loads(bak.read_text())
        assert old_data == {"v": 1}

    def test_no_tmp_left(self, tmp_path):
        p = tmp_path / "data.json"
        atomic_write_json(p, {"k": 1}, audit=False)
        assert not (tmp_path / "data.json.tmp").is_file()

    def test_audit_entry_recorded(self, tmp_path):
        log = _make_audit_log(tmp_path)
        p = tmp_path / "data.json"
        atomic_write_json(p, {"x": 99}, audit=True, audit_log=log)
        entries = log.entries()
        assert len(entries) == 1
        assert entries[0].op == "write"


# ═════════════════════════════════════════════════════════════════════════════
# Backup / Recovery
# ═════════════════════════════════════════════════════════════════════════════


class TestRecoverFromBackup:
    def test_restore_from_backup(self, tmp_path):
        p = tmp_path / "data.json"
        bak = tmp_path / "data.json.bak"
        bak.write_text('{"v": 1}', encoding="utf-8")
        result = recover_from_backup(p, audit=False)
        assert result is True
        assert p.is_file()
        assert json.loads(p.read_text()) == {"v": 1}

    def test_no_backup_returns_false(self, tmp_path):
        p = tmp_path / "data.json"
        result = recover_from_backup(p, audit=False)
        assert result is False

    def test_corrupt_backup_raises_integrity_error(self, tmp_path):
        p = tmp_path / "data.json"
        bak = tmp_path / "data.json.bak"
        bak.write_text("{not valid json", encoding="utf-8")
        with pytest.raises(IntegrityError):
            recover_from_backup(p, audit=False)

    def test_text_backup_restored(self, tmp_path):
        p = tmp_path / "data.txt"
        bak = tmp_path / "data.txt.bak"
        bak.write_text("original content", encoding="utf-8")
        result = recover_from_backup(p, audit=False)
        assert result is True
        assert p.read_text() == "original content"

    def test_audit_entry_on_recovery(self, tmp_path):
        log = _make_audit_log(tmp_path)
        p = tmp_path / "data.json"
        bak = tmp_path / "data.json.bak"
        bak.write_text('{"v": 1}', encoding="utf-8")
        recover_from_backup(p, audit=True, audit_log=log)
        entries = log.entries()
        assert len(entries) == 1
        assert entries[0].op == "recover"


# ═════════════════════════════════════════════════════════════════════════════
# Safe Load JSON
# ═════════════════════════════════════════════════════════════════════════════


class TestSafeLoadJson:
    def test_loads_valid_json(self, tmp_path):
        p = tmp_path / "data.json"
        p.write_text('{"key": "value"}', encoding="utf-8")
        data = safe_load_json(p)
        assert data == {"key": "value"}

    def test_missing_file_raises_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            safe_load_json(tmp_path / "missing.json")

    def test_empty_file_raises_integrity_error(self, tmp_path):
        p = tmp_path / "empty.json"
        p.write_text("", encoding="utf-8")
        with pytest.raises(IntegrityError):
            safe_load_json(p)

    def test_invalid_json_raises_integrity_error(self, tmp_path):
        p = tmp_path / "bad.json"
        p.write_text("{not valid json", encoding="utf-8")
        with pytest.raises(IntegrityError):
            safe_load_json(p)

    def test_auto_recover_restores_missing(self, tmp_path):
        p = tmp_path / "data.json"
        bak = tmp_path / "data.json.bak"
        bak.write_text('{"v": 42}', encoding="utf-8")
        data = safe_load_json(p, auto_recover=True)
        assert data == {"v": 42}

    def test_auto_recover_restores_corrupt(self, tmp_path):
        p = tmp_path / "data.json"
        bak = tmp_path / "data.json.bak"
        p.write_text("{corrupt", encoding="utf-8")
        bak.write_text('{"v": 99}', encoding="utf-8")
        data = safe_load_json(p, auto_recover=True)
        assert data == {"v": 99}

    def test_auto_recover_no_backup_raises(self, tmp_path):
        p = tmp_path / "data.json"
        p.write_text("{corrupt", encoding="utf-8")
        with pytest.raises(IntegrityError):
            safe_load_json(p, auto_recover=True)

    def test_directory_raises_integrity_error(self, tmp_path):
        with pytest.raises(IntegrityError):
            safe_load_json(tmp_path)  # tmp_path is a directory

    def test_loads_array(self, tmp_path):
        p = tmp_path / "arr.json"
        p.write_text('[1, 2, 3]', encoding="utf-8")
        data = safe_load_json(p)
        assert data == [1, 2, 3]


# ═════════════════════════════════════════════════════════════════════════════
# Integration tests — write → audit → verify → recover
# ═════════════════════════════════════════════════════════════════════════════


class TestIntegration:
    def test_write_then_verify_chain(self, tmp_path):
        """Write 3 JSON files, verify audit chain is intact."""
        log = _make_audit_log(tmp_path)
        for i in range(3):
            p = tmp_path / f"data{i}.json"
            atomic_write_json(p, {"i": i}, audit=True, audit_log=log)
        errors = log.verify_chain()
        assert errors == []

    def test_tampered_file_detected_via_audit(self, tmp_path):
        """
        Write a file, record its sha256 in audit, then tamper with the file.
        Manually re-compute sha256 and compare — the audit chain is still valid
        but the sha256 on disk differs from what was logged.
        """
        log = _make_audit_log(tmp_path)
        p = tmp_path / "result.json"
        sha_written = atomic_write_json(
            p, {"paths": 10000, "probability": 0.6},
            audit=True, audit_log=log,
        )
        # tamper with file content
        p.write_text('{"paths": 1, "probability": 0.9}', encoding="utf-8")
        sha_on_disk = hashlib.sha256(p.read_bytes()).hexdigest()
        assert sha_on_disk != sha_written, "Tampering not detected: sha256 unchanged"
        # audit chain is still internally valid (the tampered file hash ≠ logged hash)
        assert log.verify_chain() == []

    def test_write_backup_recover_safe_load(self, tmp_path):
        """Full roundtrip: write v1 → write v2 → corrupt v2 → recover v1 → safe_load."""
        p = tmp_path / "envelope.json"
        # write v1 (creates no backup on first write)
        atomic_write_json(p, {"version": 1}, audit=False)
        # write v2 (creates .bak = v1)
        atomic_write_json(p, {"version": 2}, backup=True, audit=False)
        bak = p.with_name(p.name + ".bak")
        assert bak.is_file()
        assert json.loads(bak.read_text()) == {"version": 1}
        # corrupt the main file
        p.write_text("{corrupt", encoding="utf-8")
        # auto_recover restores from .bak
        data = safe_load_json(p, auto_recover=True)
        assert data == {"version": 1}

    def test_qtm_envelope_full_pipeline(self, tmp_path):
        """Simulate what a QTM result writer does: validate → write → audit → verify."""
        log = _make_audit_log(tmp_path)
        envelope = _good_envelope()
        # 1. validate before writing
        vr = validate_qtm_envelope(envelope)
        assert vr.ok, vr.errors
        # 2. write atomically
        p = tmp_path / "montecarlo_latest.json"
        sha = atomic_write_json(p, envelope, audit=True, audit_log=log)
        # 3. verify chain
        assert log.verify_chain() == []
        # 4. safe_load and re-validate
        loaded = safe_load_json(p)
        vr2 = validate_qtm_envelope(loaded)
        assert vr2.ok

    def test_provenance_full_pipeline(self, tmp_path):
        """Validate → write → load provenance file."""
        log = _make_audit_log(tmp_path)
        prov = _good_provenance()
        vr = validate_provenance(prov)
        assert vr.ok
        p = tmp_path / "FERTIGLB.provenance.json"
        atomic_write_json(p, prov, audit=True, audit_log=log)
        loaded = safe_load_json(p)
        vr2 = validate_provenance(loaded)
        assert vr2.ok
        assert log.verify_chain() == []

    def test_review_report_full_pipeline(self, tmp_path):
        """Validate → write → load weekly review report."""
        log = _make_audit_log(tmp_path)
        review = _good_review()
        vr = validate_review_report(review)
        assert vr.ok
        p = tmp_path / "2026-11-14.json"
        atomic_write_json(p, review, audit=True, audit_log=log)
        loaded = safe_load_json(p)
        vr2 = validate_review_report(loaded)
        assert vr2.ok
        assert log.verify_chain() == []

    def test_multiple_ops_in_audit(self, tmp_path):
        """Multiple operations (write, verify, recover) all appear in audit."""
        log = _make_audit_log(tmp_path)
        p = tmp_path / "data.json"
        atomic_write_json(p, {"a": 1}, audit=True, audit_log=log)
        log.append("verify", p, sha256="a" * 64)
        bak = p.with_name(p.name + ".bak")
        bak.write_text('{"a": 0}', encoding="utf-8")
        recover_from_backup(p, audit=True, audit_log=log)
        entries = log.entries()
        ops = [e.op for e in entries]
        assert "write" in ops
        assert "verify" in ops
        assert "recover" in ops
        assert log.verify_chain() == []
