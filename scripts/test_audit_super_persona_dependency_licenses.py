#!/usr/bin/env python3
"""Tests for the Super Persona dependency-license audit. No network required."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

import audit_super_persona_dependency_licenses as audit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


class ExpressionTests(unittest.TestCase):
    def test_or_options_and_strong_copyleft_alternative(self):
        analysis = audit.analyse_expression("Apache-2.0 OR GPL-2.0-only")
        self.assertEqual(analysis["preferred_options"], ["Apache-2.0"])
        self.assertIn("strong_copyleft_alternative", analysis["flags"])
        self.assertNotIn("unknown_license_id", analysis["flags"])

    def test_lgpl_is_flagged_but_permissive_option_exists(self):
        analysis = audit.analyse_expression("MIT OR Apache-2.0 OR LGPL-2.1-or-later")
        self.assertIn("lgpl_alternative", analysis["flags"])
        self.assertEqual(analysis["preferred_options"], ["Apache-2.0", "MIT"])

    def test_legacy_slash_is_normalized_to_or(self):
        analysis = audit.analyse_expression("MIT/Apache-2.0")
        self.assertEqual(analysis["normalized"], "MIT OR Apache-2.0")
        self.assertIn("legacy_slash_normalized_to_or", analysis["flags"])
        self.assertEqual(analysis["preferred_options"], ["Apache-2.0", "MIT"])

    def test_compound_and_font_license_is_flagged(self):
        analysis = audit.analyse_expression("(MIT OR Apache-2.0) AND OFL-1.1 AND Ubuntu-font-1.0")
        self.assertIn("font_or_special_license_review", analysis["flags"])
        self.assertIn("no_preferred_code_license_option", analysis["flags"])
        self.assertEqual(analysis["preferred_options"], [])

    def test_and_requires_all_options(self):
        analysis = audit.analyse_expression("MIT AND (Apache-2.0 OR ISC)")
        self.assertEqual(analysis["preferred_options"], ["Apache-2.0 AND MIT", "ISC AND MIT"])

    def test_unknown_id_and_missing_are_flagged(self):
        self.assertIn("unknown_license_id", audit.analyse_expression("LicenseRef-Nobody-Knows")["flags"])
        self.assertIn("missing_license", audit.analyse_expression(None)["flags"])

    def test_exception_is_known(self):
        analysis = audit.analyse_expression("Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT")
        self.assertEqual(analysis["unknown_exceptions"], [])
        self.assertIn("Apache-2.0", analysis["preferred_options"])
        self.assertIn("MIT", analysis["preferred_options"])


class GraphTests(unittest.TestCase):
    def test_scope_closure(self):
        nodes = {
            "a": {"deps": [{"pkg": "b"}]},
            "b": {"deps": [{"pkg": "c"}]},
            "c": {"deps": []},
            "d": {"deps": []},
        }
        self.assertEqual(audit.closure(["a"], nodes), {"a", "b", "c"})

    def test_purl_roundtrip_characters(self):
        self.assertEqual(audit.purl("foo", "1.2.3"), "pkg:cargo/foo@1.2.3")
        self.assertEqual(audit.purl("wasi", "0.11.1+wasi-snapshot-preview1"), "pkg:cargo/wasi@0.11.1+wasi-snapshot-preview1")


class GeneratedArtifactTests(unittest.TestCase):
    def test_generated_dependency_audit_is_current(self):
        result = subprocess.run(
            [sys.executable, "-B", str(HERE / "audit_super_persona_dependency_licenses.py"), "--check"],
            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout)


if __name__ == "__main__":
    unittest.main()
