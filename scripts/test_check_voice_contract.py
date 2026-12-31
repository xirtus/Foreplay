#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Unit tests for scripts/check_voice_contract.py."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "check_voice_contract.py"
SPEC = importlib.util.spec_from_file_location("check_voice_contract", SCRIPT)
assert SPEC and SPEC.loader
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


class VoiceContractTests(unittest.TestCase):
    def test_valid_3col_and_stress_digits(self) -> None:
        csv = (
            "sound,start_s,end_s\n"
            "sil,0.0,0.12\n"
            "M,0.12,0.20\n"
            "AA1,0.20,0.38\n"
            "NG,0.38,0.45\n"
            "IY1,0.45,0.60\n"
            "IH1,0.60,0.72\n"
            "OW1,0.72,0.90\n"
            "UW1,0.90,1.05\n"
        )
        self.assertEqual(MOD.validate_csv_text(csv), [])

    def test_valid_9col_viseme_csv(self) -> None:
        csv = (
            "sound,start_s,end_s,viseme_id,jaw,funnel,pucker,smile,press\n"
            "IY1,0.0,0.05,11,0.1,0.0,0.0,0.6,0.0\n"
            "IH1,0.05,0.10,12,0.2,0.0,0.0,0.2,0.0\n"
            "NG,0.10,0.14,8,0.1,0.0,0.0,0.0,0.0\n"
            "W,0.14,0.19,9,0.2,0.5,0.3,0.0,0.0\n"
            "AO1,0.19,0.26,10,0.7,0.1,0.0,0.0,0.0\n"
            "OW1,0.26,0.34,13,0.4,0.7,0.6,0.0,0.0\n"
            "UW1,0.34,0.42,14,0.2,0.6,0.9,0.0,0.0\n"
        )
        self.assertEqual(MOD.validate_csv_text(csv), [])

    def test_rejects_mismatch_overlap_nan_and_bounds(self) -> None:
        bad_id = "sound,start_s,end_s,viseme_id,jaw,funnel,pucker,smile,press\nOW1,0.0,0.1,10,0.4,0.7,0.6,0.0,0.0\n"
        self.assertTrue(any("mismatch" in e for e in MOD.validate_csv_text(bad_id)))

        bad_w = "sound,start_s,end_s,viseme_id,jaw,funnel,pucker,smile,press\nOW1,0.0,0.1,13,1.5,0.7,0.6,0.0,0.0\n"
        self.assertTrue(any("out of range" in e for e in MOD.validate_csv_text(bad_w)))

        bad_overlap = "sound,start_s,end_s\nAA1,0.0,0.3\nM,0.2,0.4\n"
        self.assertTrue(any("overlapping" in e for e in MOD.validate_csv_text(bad_overlap)))
        self.assertEqual(MOD.validate_csv_text(bad_overlap, allow_overlap=True), [])

        bad_nan = "sound,start_s,end_s\nAA1,nan,0.3\n"
        self.assertTrue(any("non-finite" in e for e in MOD.validate_csv_text(bad_nan)))

        bad_rev = "sound,start_s,end_s\nAA1,0.5,0.2\n"
        self.assertTrue(any("invalid range" in e for e in MOD.validate_csv_text(bad_rev)))

        bad_ph = "sound,start_s,end_s\nQQ,0.0,0.2\n"
        self.assertTrue(any("unknown ARPAbet" in e for e in MOD.validate_csv_text(bad_ph)))

        self.assertTrue(any("zero phoneme rows" in e for e in MOD.validate_csv_text("sound,start_s,end_s\n")))

    def test_cli_validates_directory_and_gpl_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "hello.csv"
            p.write_text("sound,start_s,end_s\nm,0,0.1\naa,0.1,0.4\n", encoding="utf-8")
            self.assertEqual(MOD.main([tmp]), 0)
            bad = Path(tmp) / "bad.csv"
            bad.write_text("qq,0,1\n", encoding="utf-8")
            self.assertEqual(MOD.main([tmp]), 1)

    def test_rust_parity_helper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "npc_voice.rs"
            fake.write_text(' '.join(f'b"{k}"' for k in MOD.CANONICAL_VISEME_MAP), encoding="utf-8")
            self.assertEqual(MOD.check_rust_table_parity(fake), [])
            fake.write_text('b"sil"', encoding="utf-8")
            self.assertTrue(len(MOD.check_rust_table_parity(fake)) > 0)

    def test_workspace_gpl_boundary_direct_transitive_renamed_target_and_optional(self) -> None:
        def write_crate(root: Path, name: str, license_id: str, extra: str = "") -> None:
            cdir = root / "crates" / name
            cdir.mkdir(parents=True, exist_ok=True)
            (cdir / "Cargo.toml").write_text(
                f'[package]\nname = "{name}"\nversion = "0.1.0"\nedition = "2024"\nlicense = "{license_id}"\n{extra}',
                encoding="utf-8",
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_crate(root, "tool-gpl", "GPL-3.0-only")
            write_crate(root, "rt-clean", "MPL-2.0")
            write_crate(root, "gpl-uses-mpl", "GPL-3.0-only", '[dependencies]\nrt-clean = { path = "../rt-clean" }\n')
            write_crate(root, "rt-direct", "MPL-2.0", '[dependencies]\ntool-gpl = { path = "../tool-gpl" }\n')
            write_crate(root, "rt-mid", "MPL-2.0", '[dependencies]\nalias = { package = "tool-gpl", path = "../tool-gpl" }\n')
            write_crate(root, "rt-top", "MPL-2.0", '[dependencies]\nrt-mid = { path = "../rt-mid" }\n')
            write_crate(root, "rt-target", "MPL-2.0", '[target.\'cfg(unix)\'.build-dependencies]\ntool-gpl = { path = "../tool-gpl" }\n')
            write_crate(root, "rt-opt", "MPL-2.0", '[dependencies]\ntool-gpl = { path = "../tool-gpl", optional = true }\n')

            leaks = MOD.check_workspace_gpl_boundary(root)
            self.assertIn("rt-direct -> tool-gpl (GPL-3.0-only)", leaks)
            self.assertIn("rt-mid -> tool-gpl (GPL-3.0-only)", leaks)
            self.assertIn("rt-top -> rt-mid -> tool-gpl (GPL-3.0-only)", leaks)
            self.assertIn("rt-target -> tool-gpl (GPL-3.0-only)", leaks)
            self.assertFalse(any(x.startswith("rt-opt") for x in leaks))
            self.assertFalse(any(x.startswith("gpl-uses-mpl") for x in leaks))
            self.assertFalse(any(x.startswith("rt-clean") for x in leaks))

            opt_leaks = MOD.check_workspace_gpl_boundary(root, include_optional=True)
            self.assertIn("rt-opt -> tool-gpl (GPL-3.0-only)", opt_leaks)

    def test_workspace_gpl_boundary_cli_manifest_only_on_repo(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        self.assertEqual(MOD.main(["--check-gpl", "--manifest-only", "--repo-root", str(repo_root)]), 0)


if __name__ == "__main__":
    unittest.main()
