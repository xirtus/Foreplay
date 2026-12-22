#!/usr/bin/env python3
"""Tests for verify_super_persona_release_clearance. No network or local references needed."""

from __future__ import annotations

import copy
import hashlib
import json
import plistlib
import tempfile
import unittest
from pathlib import Path

import verify_super_persona_release_clearance as gate


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def manifest() -> dict:
    return {
        "schema": gate.SCHEMA,
        "licenses": {
            "Apache-2.0": {"name": "Apache 2.0", "text_path": None},
            "MPL-2.0": {"name": "MPL 2.0", "text_path": None},
            "LicenseRef-Foreplay-Original": {"name": "Original", "text_path": None},
        },
        "scan": {
            "asset_extensions": [".glb", ".png", ".bin"],
            "asset_roots": ["assets/"],
            "forbidden_path_tokens": ["halloween", "mc_tina", "humanoit"],
            "forbidden_path_components": ["port_mounts"],
            "developer_path_marker": "/Users/example",
            "allowed_workspace_licenses": ["MPL-2.0", "GPL-3.0-only"],
        },
        "required_files": [],
        "entries": [],
        "bundle_assets": [],
    }


class GateTests(unittest.TestCase):
    def test_manifest_validation_rejects_unknown_license_and_bad_digest(self):
        data = manifest()
        data["entries"] = [{
            "id": "asset", "path": "assets/a.png", "sha256": "0" * 64,
            "license_id": "Unknown-1.0", "redistribution": "approved",
        }]
        errors = gate.validate_manifest(data)
        self.assertTrue(any("unknown license id" in e for e in errors))
        data["entries"][0]["license_id"] = "Apache-2.0"
        data["entries"][0]["sha256"] = "not-a-sha"
        errors = gate.validate_manifest(data)
        self.assertTrue(any("invalid sha256" in e for e in errors))

    def test_repository_scan_accepts_allowlisted_and_rejects_unknown_asset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "assets").mkdir()
            payload = b"owned-png"
            (root / "assets" / "allowed.png").write_bytes(payload)
            data = manifest()
            data["entries"] = [{
                "id": "allowed", "path": "assets/allowed.png", "sha256": sha(payload),
                "bytes": len(payload), "license_id": "LicenseRef-Foreplay-Original",
                "redistribution": "approved", "origin": "test",
            }]
            report = gate.Report()
            gate.check_entries(root, data, report)
            gate.scan_repository(root, data, report)
            self.assertEqual(report.errors, [])
            (root / "assets" / "unlisted.png").write_bytes(b"other")
            report = gate.Report()
            gate.scan_repository(root, data, report)
            self.assertTrue(any("has no allowlist entry" in e and "unlisted.png" in e for e in report.errors))

    def test_repository_scan_rejects_reference_named_asset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "assets").mkdir()
            (root / "assets" / "halloween_preview.png").write_bytes(b"ref")
            data = manifest()
            report = gate.Report()
            gate.scan_repository(root, data, report)
            self.assertTrue(any("reference-like asset filename" in e for e in report.errors))

    def test_bundle_requires_allowed_hash_and_license_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "Bundle.app"
            bundle.mkdir()
            starter = b"fake-starter-bytes"
            license_text = b"fake-mhr-license"
            (bundle / "Starter.glb").write_bytes(starter)
            (bundle / "LICENSE.txt").write_bytes(license_text)
            data = manifest()
            data["bundle_assets"] = [{
                "sha256": sha(starter), "name_hint": "Starter.glb",
                "license_id": "Apache-2.0", "redistribution": "approved_with_notice",
                "required_license_sha256": sha(license_text),
            }]
            report = gate.Report()
            gate.scan_bundle(bundle, data, report)
            self.assertEqual(report.errors, [])
            (bundle / "LICENSE.txt").unlink()
            report = gate.Report()
            gate.scan_bundle(bundle, data, report)
            self.assertTrue(any("requires its license text" in e for e in report.errors))

    def test_bundle_rejects_unlisted_reference_asset(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "Bundle.app"
            bundle.mkdir()
            (bundle / "mc_tina.png").write_bytes(b"reference")
            report = gate.Report()
            gate.scan_bundle(bundle, manifest(), report)
            self.assertTrue(any("reference-like asset filename" in e for e in report.errors))

    def test_bundle_rejects_info_plist_reference_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "Bundle.app"
            bundle.mkdir()
            with (bundle / "Info.plist").open("wb") as stream:
                plistlib.dump({
                    "LSEnvironment": {"FOREPLAY_PERSONA_CHARACTER": "/Users/example/humanoit/Petite.glb"}
                }, stream)
            report = gate.Report()
            gate.scan_bundle(bundle, manifest(), report)
            self.assertTrue(any("LSEnvironment" in e for e in report.errors))
            self.assertTrue(any("developer home path" in e for e in report.errors))

    def test_workspace_license_fields_must_be_known(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "crates" / "a").mkdir(parents=True)
            (root / "crates" / "b").mkdir(parents=True)
            (root / "Cargo.toml").write_text('[workspace]\nmembers = ["crates/a", "crates/b"]\n')
            (root / "crates" / "a" / "Cargo.toml").write_text('[package]\nname = "a"\nlicense = "MPL-2.0"\n')
            (root / "crates" / "b" / "Cargo.toml").write_text('[package]\nname = "b"\nlicense = "MIT"\n')
            report = gate.Report()
            gate.workspace_license_check(root, manifest(), report)
            self.assertTrue(any("unknown/unexpected workspace crate license" in e and "crates/b" in e for e in report.errors))

    def test_bundle_asset_conditional_warns_not_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "Bundle.app"
            bundle.mkdir()
            payload = b"conditional-starter"
            (bundle / "Starter.glb").write_bytes(payload)
            data = manifest()
            data["bundle_assets"] = [{
                "sha256": sha(payload), "name_hint": "Starter.glb",
                "license_id": "Apache-2.0", "redistribution": "conditional",
                "conditions": ["owner record"],
            }]
            report = gate.Report()
            gate.scan_bundle(bundle, data, report)
            self.assertEqual(report.errors, [])
            self.assertTrue(any("conditional bundle asset" in w for w in report.warnings))


if __name__ == "__main__":
    unittest.main()
