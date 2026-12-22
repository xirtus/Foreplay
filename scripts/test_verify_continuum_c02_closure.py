#!/usr/bin/env python3
"""Tests for verify_continuum_c02_closure (no GPU, network, or file writes)."""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

import verify_continuum_c02_closure as gate

DOC = Path(gate.ROOT) / gate.GATE_DOC


class VerifyContinuumC02ClosureTests(unittest.TestCase):
    def test_repo_gate_table_verifies(self) -> None:
        result = gate.verify(gate.ROOT)
        self.assertFalse(result["closed"])
        self.assertEqual(result["overall_verdict"], "NOT_CLOSED")
        self.assertEqual(
            result["verdict_counts"],
            {"PASS": 3, "PARTIAL": 4, "FAIL": 0, "NOT_MEASURED": 0},
        )
        self.assertEqual(result["changed_pixels"], 19842)
        self.assertEqual(result["total_pixels"], 36864)
        self.assertEqual(result["particle_step_p95_ms"], 1.146875)
        self.assertEqual(result["surface_overlay_p95_ms"], 2.690333)

    def test_closed_with_partial_gate_is_rejected(self) -> None:
        doc = copy.deepcopy(json.loads(DOC.read_text()))
        doc["overall"].update(
            {"closed": True, "verdict": "CLOSED", "closure_claim": True}
        )
        doc["overall"]["verdict_counts"] = {
            "PASS": 6, "PARTIAL": 1, "FAIL": 0, "NOT_MEASURED": 0
        }
        with self.assertRaises(gate.VerificationError):
            gate.validate_overall(doc)

    def test_closed_requires_seven_pass_and_matching_counts(self) -> None:
        doc = copy.deepcopy(json.loads(DOC.read_text()))
        for g in doc["gates"]:
            g["verdict"] = "PASS"
        doc["overall"].update(
            {
                "closed": True,
                "verdict": "CLOSED",
                "closure_claim": True,
                "verdict_counts": {"PASS": 7, "PARTIAL": 0, "FAIL": 0, "NOT_MEASURED": 0},
            }
        )
        self.assertTrue(gate.validate_overall(doc)["closed"])
        doc["overall"]["verdict_counts"] = {
            "PASS": 6, "PARTIAL": 1, "FAIL": 0, "NOT_MEASURED": 0
        }
        with self.assertRaises(gate.VerificationError):
            gate.validate_overall(doc)

    def test_missing_gate_is_rejected(self) -> None:
        doc = copy.deepcopy(json.loads(DOC.read_text()))
        doc["gates"].pop()
        with self.assertRaises(gate.VerificationError):
            gate.validate_overall(doc)


if __name__ == "__main__":
    unittest.main()
