#!/usr/bin/env python3
"""Standalone negative tests for scripts/verify_rea_evidence_ledger.py.

Run with: python3 docs/ports/convergence/rea/test_ledger_validator.py
Uses only the stdlib; does not compile or execute any feature crate.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
LEDGER = Path(__file__).resolve().parent
VALIDATOR = ROOT / "scripts" / "verify_rea_evidence_ledger.py"

spec = importlib.util.spec_from_file_location("rea_ledger_validator", VALIDATOR)
if spec is None or spec.loader is None:
    raise SystemExit(f"cannot load validator at {VALIDATOR}")
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)

ROLE_FOR_FILE = {
    "sources.json": "sources",
    "claims.json": "claims",
    "unknowns.json": "unknowns",
    "owners.json": "owners",
    "gates.json": "gates",
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class LedgerValidatorTests(unittest.TestCase):
    maxDiff = None

    def run_mutated(self, filename: str, mutate) -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "rea"
            shutil.copytree(LEDGER, dst)
            payload = json.loads((dst / filename).read_text(encoding="utf-8"))
            mutate(payload)
            text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
            (dst / filename).write_text(text, encoding="utf-8")
            role = ROLE_FOR_FILE[filename]
            manifest_path = dst / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["files"][role]["sha256"] = sha256(text.encode("utf-8"))
            manifest["files"][role]["record_count"] = len(payload["records"])
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            errors, _summary = V.validate(ROOT, dst)
            return errors

    def assert_error_contains(self, errors: list[str], needle: str) -> None:
        self.assertTrue(any(needle in error for error in errors), f"expected {needle!r} in {errors!r}")

    def test_repository_ledger_passes(self) -> None:
        errors, summary = V.validate(ROOT, LEDGER)
        self.assertEqual(errors, [])
        self.assertGreaterEqual(summary["claims"], 20)
        self.assertLessEqual(summary["claims"], 200)
        # Wave J-M refresh: 114 claims, 34 proof-scoped verified claims (Wave C
        # REA-E-0040/0043/0045 plus later hardware receipts); each must satisfy
        # the validator's hardware-gate rules above.
        self.assertGreaterEqual(summary["status_counts"].get("verified", 0), 1)
        self.assertGreater(summary["unknowns_open"], 0)

    def test_missing_source_path_fails(self) -> None:
        def mutate(payload):
            payload["records"][0]["path"] = "crates/this-file-does-not-exist-rea.rs"
        errors = self.run_mutated("sources.json", mutate)
        self.assert_error_contains(errors, "missing source path")

    def test_missing_source_line_fails(self) -> None:
        def mutate(payload):
            payload["records"][0]["line_end"] = 10_000_000
        errors = self.run_mutated("sources.json", mutate)
        self.assert_error_contains(errors, "missing source line(s)")

    def test_unknown_field_fails(self) -> None:
        def mutate(payload):
            payload["records"][0]["fabricated_field"] = "not in schema"
        errors = self.run_mutated("claims.json", mutate)
        self.assert_error_contains(errors, "unknown field")

    def test_dangling_evidence_fails(self) -> None:
        def mutate(payload):
            payload["records"][0]["source_ids"].append("REA-S-9999")
        errors = self.run_mutated("claims.json", mutate)
        self.assert_error_contains(errors, "dangling source")

    def test_dangling_owner_fails(self) -> None:
        def mutate(payload):
            payload["records"][0]["owner_id"] = "REA-O-NOT-AN-OWNER"
        errors = self.run_mutated("claims.json", mutate)
        self.assert_error_contains(errors, "dangling owner")

    def test_dangling_unknown_and_gate_fail(self) -> None:
        def mutate_unknown(payload):
            payload["records"][0]["unknown_ids"].append("REA-U-9999")
        errors = self.run_mutated("claims.json", mutate_unknown)
        self.assert_error_contains(errors, "dangling unknown")

        def mutate_gate(payload):
            payload["records"][0]["gate_ids"].append("REA-G-9999")
        errors = self.run_mutated("claims.json", mutate_gate)
        self.assert_error_contains(errors, "dangling gate")

    def test_dangling_skip_link_fails(self) -> None:
        def mutate(payload):
            payload["records"][0]["claim_ids"].append("REA-E-9999")
            payload["records"][0]["status"] = "skipped-unavailable"
        errors = self.run_mutated("gates.json", mutate)
        self.assert_error_contains(errors, "dangling claim")

    def test_skipped_gate_without_reason_fails(self) -> None:
        def mutate(payload):
            for gate in payload["records"]:
                if gate["status"] == "skipped-unavailable":
                    gate["skip_reason"] = None
                    break
        errors = self.run_mutated("gates.json", mutate)
        self.assert_error_contains(errors, "needs a non-empty skip_reason")

    def test_verified_claim_without_runtime_gate_fails(self) -> None:
        def mutate(payload):
            for claim in payload["records"]:
                if claim["evidence_id"] == "REA-E-0002":
                    claim["status"] = "verified"
                    break
        errors = self.run_mutated("claims.json", mutate)
        self.assert_error_contains(errors, "needs a passing test/runtime/perf/visual gate")

    def test_skipped_gate_cannot_close_claim(self) -> None:
        def mutate(payload):
            for claim in payload["records"]:
                if "REA-G-0003" in claim["gate_ids"]:
                    claim["status"] = "closed"
                    break
        errors = self.run_mutated("claims.json", mutate)
        self.assert_error_contains(errors, "non-pass gates")

    def test_target_hash_drift_fails(self) -> None:
        def mutate(payload):
            payload["records"][0]["target"]["file_sha256"] = "0" * 64
        errors = self.run_mutated("claims.json", mutate)
        self.assert_error_contains(errors, "target file sha256 mismatch")

    def test_source_excerpt_drift_fails(self) -> None:
        def mutate(payload):
            payload["records"][0]["excerpt_sha256"] = "0" * 64
        errors = self.run_mutated("sources.json", mutate)
        self.assert_error_contains(errors, "excerpt_sha256 mismatch")

    def test_duplicate_claim_id_fails(self) -> None:
        def mutate(payload):
            payload["records"][1]["evidence_id"] = payload["records"][0]["evidence_id"]
        errors = self.run_mutated("claims.json", mutate)
        self.assert_error_contains(errors, "duplicate evidence_id")

    def test_manifest_record_count_mismatch_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "rea"
            shutil.copytree(LEDGER, dst)
            manifest_path = dst / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["files"]["claims"]["record_count"] += 1
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            errors, _summary = V.validate(ROOT, dst)
        self.assert_error_contains(errors, "record_count")

    def test_required_coverage_row_removed_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "rea"
            shutil.copytree(LEDGER, dst)
            manifest_path = dst / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["coverage"]["required_row_refs"].append("T-99")
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            errors, _summary = V.validate(ROOT, dst)
        self.assert_error_contains(errors, "required row 'T-99' has no claim")


if __name__ == "__main__":
    unittest.main(verbosity=2)
