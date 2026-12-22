#!/usr/bin/env python3
"""Tests for verify_continuum_c02_closure_v2 (no GPU, network, or file writes)."""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

import verify_continuum_c02_closure_v2 as gate

DOC = Path(gate.ROOT) / gate.GATE_DOC


class VerifyContinuumC02ClosureV2Tests(unittest.TestCase):
    def test_repo_gate_table_verifies(self) -> None:
        result = gate.verify(gate.ROOT)
        self.assertFalse(result["closed"])
        self.assertEqual(result["overall_verdict"], "NOT_CLOSED")
        self.assertEqual(
            result["verdict_counts"],
            {"PASS": 5, "PARTIAL": 1, "FAIL": 1, "NOT_MEASURED": 0},
        )
        self.assertEqual(
            {gid: g["verdict"] for gid, g in result["gates"].items()},
            {
                "G1": "PARTIAL",
                "G2": "FAIL",
                "G3": "PASS",
                "G4": "PASS",
                "G5": "PASS",
                "G6": "PASS",
                "G7": "PASS",
            },
        )
        self.assertEqual(result["g2_pipelined_pass_count"], 1)
        self.assertEqual(result["g3_particle_step_p95_ms"], 1.596292)
        self.assertEqual(result["g2_release_frame_wall_p95_ms"], 67.296791)
        self.assertEqual(result["g4_shared_changed_pixels"], 0)
        self.assertEqual(result["g6_scene_changed_pixels"], 19847)

    def test_closed_with_fail_gate_is_rejected(self) -> None:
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

    def test_g2_cannot_be_pass_with_only_one_of_four_repeats(self) -> None:
        doc = copy.deepcopy(json.loads(DOC.read_text()))
        for g in doc["gates"]:
            if g["id"] == "G2":
                g["verdict"] = "PASS"
        doc["overall"]["verdict_counts"] = {
            "PASS": 6, "PARTIAL": 1, "FAIL": 0, "NOT_MEASURED": 0
        }
        # Overall logic alone would accept this unlocked draft; the recorded
        # snapshot guard must reject G2=PASS while the pipelined repeats are 1/4.
        gate.validate_overall(doc)
        with self.assertRaises(gate.VerificationError):
            gate.validate_snapshot(doc)


if __name__ == "__main__":
    unittest.main()
