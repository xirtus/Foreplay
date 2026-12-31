#!/usr/bin/env python3
"""Unit tests for scripts/check_eris_c_abi_drift.py (pure stdlib)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
import io

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import check_eris_c_abi_drift as drift  # noqa: E402


class TestCheckErisCAbiDrift(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = REPO_ROOT / "crates" / "foreplay-eris"
        cls.cartridge_rs = (base / "src" / "society" / "cartridge.rs").read_text(encoding="utf-8")
        cls.culture_field_rs = (base / "src" / "society" / "culture_field.rs").read_text(encoding="utf-8")
        cls.header_h = (base / "include" / "foreplay_eris_society.h").read_text(encoding="utf-8")
        cls.c_abi_md = (base / "docs" / "C_ABI.md").read_text(encoding="utf-8")

    def test_live_repo_passes_28_28_28(self):
        report = drift.check_repo_root(REPO_ROOT)
        self.assertTrue(report["ok"], f"unexpected live drift: {report['errors']}")
        counts = report["counts"]
        self.assertEqual(counts["symbols_rust"], 28)
        self.assertEqual(counts["symbols_header"], 28)
        self.assertEqual(counts["symbols_md"], 28)
        self.assertEqual(counts["forecast_size_rust"], 72)
        self.assertEqual(counts["forecast_size_header"], 72)
        self.assertEqual(counts["forecast_size_md"], 72)
        self.assertEqual(counts["forecast_fields"], 10)
        self.assertEqual(counts["constants_rust"], counts["constants_header"])
        self.assertEqual(counts["constants_header"], counts["constants_md"])

    def test_fails_on_dropped_symbol_in_header_or_docs_or_rust(self):
        dropped_h = self.header_h.replace("int32_t eris_cartridge_barge_in_count(", "/* dropped */ int32_t removed_sym(")
        rep_h = drift.check_drift(self.cartridge_rs, dropped_h, self.c_abi_md, culture_field_rs=self.culture_field_rs)
        self.assertFalse(rep_h["ok"])
        self.assertTrue(any("eris_cartridge_barge_in_count" in e for e in rep_h["errors"]))

        dropped_md = self.c_abi_md.replace(", `eris_time_crystal_forecast`", "")
        rep_md = drift.check_drift(self.cartridge_rs, self.header_h, dropped_md, culture_field_rs=self.culture_field_rs)
        self.assertFalse(rep_md["ok"])
        self.assertTrue(any("eris_time_crystal_forecast" in e for e in rep_md["errors"]))

        dropped_rs = self.cartridge_rs.replace("pub unsafe extern \"C\" fn eris_cartridge_step_seconds(", "pub unsafe extern \"C\" fn eris_removed_fn(")
        rep_rs = drift.check_drift(dropped_rs, self.header_h, self.c_abi_md, culture_field_rs=self.culture_field_rs)
        self.assertFalse(rep_rs["ok"])
        self.assertTrue(any("eris_cartridge_step_seconds" in e for e in rep_rs["errors"]))

    def test_fails_on_renamed_or_drifted_constant(self):
        renamed_const = self.header_h.replace("ERIS_ERR_PANIC            (-8)", "ERIS_ERR_PANIC_RENAMED    (-8)")
        rep = drift.check_drift(self.cartridge_rs, renamed_const, self.c_abi_md, culture_field_rs=self.culture_field_rs)
        self.assertFalse(rep["ok"])
        self.assertTrue(any("ERIS_ERR_PANIC" in e for e in rep["errors"]))

        drifted_val = self.c_abi_md.replace("| `ERIS_MAX_FORECAST_QUARTERS` | `100000u` |", "| `ERIS_MAX_FORECAST_QUARTERS` | `50000u` |")
        rep2 = drift.check_drift(self.cartridge_rs, self.header_h, drifted_val, culture_field_rs=self.culture_field_rs)
        self.assertFalse(rep2["ok"])
        self.assertTrue(any("ERIS_MAX_FORECAST_QUARTERS" in e and "50000" in e for e in rep2["errors"]))

        drifted_rs = self.cartridge_rs.replace("pub const ERIS_ERR_INVALID_VALUE: i32 = -7;", "pub const ERIS_ERR_INVALID_VALUE: i32 = -77;")
        rep3 = drift.check_drift(drifted_rs, self.header_h, self.c_abi_md, culture_field_rs=self.culture_field_rs)
        self.assertFalse(rep3["ok"])
        self.assertTrue(any("ERIS_ERR_INVALID_VALUE" in e for e in rep3["errors"]))

    def test_fails_on_drifted_offsetof_and_struct_size(self):
        bad_off_h = self.header_h.replace(
            "offsetof(ErisForecastResult, timeline_checksum) == 56u",
            "offsetof(ErisForecastResult, timeline_checksum) == 52u",
        )
        rep = drift.check_drift(self.cartridge_rs, bad_off_h, self.c_abi_md, culture_field_rs=self.culture_field_rs)
        self.assertFalse(rep["ok"])
        self.assertTrue(any("offsetof(timeline_checksum)" in e for e in rep["errors"]))

        bad_size_md = self.c_abi_md.replace("Layout (`72` bytes", "Layout (`80` bytes")
        rep2 = drift.check_drift(self.cartridge_rs, self.header_h, bad_size_md, culture_field_rs=self.culture_field_rs)
        self.assertFalse(rep2["ok"])
        self.assertTrue(any("size drift" in e for e in rep2["errors"]))

        bad_type_h = self.header_h.replace("uint32_t quarters;", "int32_t quarters;")
        rep3 = drift.check_drift(self.cartridge_rs, bad_type_h, self.c_abi_md, culture_field_rs=self.culture_field_rs)
        self.assertFalse(rep3["ok"])
        self.assertTrue(any("fields drift" in e for e in rep3["errors"]))

    def test_accepts_raw_static_assert_forms(self):
        raw_assert_h = self.header_h.replace("ERIS_INTERNAL_STATIC_ASSERT(", "_Static_assert(")
        rep = drift.check_drift(self.cartridge_rs, raw_assert_h, self.c_abi_md, culture_field_rs=self.culture_field_rs)
        self.assertTrue(rep["ok"], f"expected _Static_assert parity: {rep['errors']}")

    def test_cli_json_and_exit_code(self):
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            rc = drift.main(["--repo-root", str(REPO_ROOT), "--json"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["ok"])
        self.assertEqual(parsed["counts"]["symbols_rust"], 28)


if __name__ == "__main__":
    unittest.main()
