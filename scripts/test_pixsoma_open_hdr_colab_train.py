#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Unit tests for scripts/pixsoma_open_hdr_colab_train.py."""

from __future__ import annotations

import json
import math
import pathlib
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pixsoma_open_hdr_colab_train as trainer  # noqa: E402


class TestLicenseLedgerGate(unittest.TestCase):
    def setUp(self) -> None:
        self.gate = trainer.LicenseLedgerGate()

    def test_accepts_verified_open_hdr_datasets(self) -> None:
        approved = self.gate.validate_datasets(["hdr-gs", "wildrelight", "s2r-hdr"])
        self.assertEqual([d.dataset_id for d in approved], ["hdr-gs", "wildrelight", "s2r-hdr"])
        for ds in approved:
            self.assertTrue(ds.license_spdx)
            self.assertTrue(ds.credit_line)

    def test_rejects_restricted_and_unchecked_datasets(self) -> None:
        for forbidden in (
            "cinetechbench",
            "cinematika",
            "netflix-sparks",
            "blender-studio-open-movies",
            "loc-national-screening-room",
            "nonexistent-dataset",
        ):
            with self.subTest(dataset=forbidden):
                with self.assertRaises(trainer.LicenseGateError):
                    self.gate.validate_datasets([forbidden])

    def test_rejects_empty_dataset_list(self) -> None:
        with self.assertRaises(trainer.LicenseGateError):
            self.gate.validate_datasets([])

    def test_rejects_sdr_clips_and_copyrighted_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            clips_dir = root / "Movies" / "clips"
            clips_dir.mkdir(parents=True)
            with self.assertRaises(trainer.LicenseGateError):
                self.gate.validate_input_paths([clips_dir])

            rh_dir = root / "Downloads" / "rayshouse_training"
            rh_dir.mkdir(parents=True)
            with self.assertRaises(trainer.LicenseGateError):
                self.gate.validate_input_paths([rh_dir])

            sdr_png = root / "frame_0001.png"
            sdr_png.write_bytes(b"fake-png")
            with self.assertRaises(trainer.LicenseGateError):
                self.gate.validate_input_paths([sdr_png])

            hdr_dir = root / "open_hdr_exrs"
            hdr_dir.mkdir()
            good_exr = hdr_dir / "scene_01.exr"
            good_exr.write_bytes(b"exr-placeholder")
            validated = self.gate.validate_input_paths([hdr_dir])
            self.assertEqual(validated, [good_exr])

            # Adding an 8-bit mp4 inside an HDR dir must fail the gate.
            bad_mp4 = hdr_dir / "clip.mp4"
            bad_mp4.write_bytes(b"mp4-placeholder")
            with self.assertRaises(trainer.LicenseGateError):
                self.gate.validate_input_paths([hdr_dir])


class TestBinaryCodecs(unittest.TestCase):
    def test_pxsm_c64_exact_layout_and_validation(self) -> None:
        params = [((i % 37) - 18) * 0.01 for i in range(trainer.PXSM_PARAM_COUNT)]
        blob = trainer.pack_pxsm_c64(params)
        self.assertEqual(len(blob), 47_444)
        rep = trainer.validate_pxsm_c64(blob)
        self.assertEqual(rep.byte_length, 47_444)
        self.assertEqual(rep.param_count, 22_888)
        self.assertEqual(rep.tensor_count, 32)
        self.assertEqual(rep.non_finite_count, 0)
        self.assertEqual(len(rep.sha256), 64)

        # Bad magic rejected
        bad_magic = b"NOPE" + blob[4:]
        with self.assertRaises(trainer.BinaryValidationError):
            trainer.validate_pxsm_c64(bad_magic)

        # Truncated payload rejected
        with self.assertRaises(trainer.BinaryValidationError):
            trainer.validate_pxsm_c64(blob[:-2])

        # Non-finite FP16 scalar (0x7E00 NaN) rejected
        corrupted = bytearray(blob)
        corrupted[-2:] = struct.pack("<H", 0x7E00)
        with self.assertRaises(trainer.BinaryValidationError):
            trainer.validate_pxsm_c64(bytes(corrupted))

        # All-zero payload rejected
        zero_blob = trainer.pack_pxsm_c64([0.0] * trainer.PXSM_PARAM_COUNT)
        with self.assertRaises(trainer.BinaryValidationError):
            trainer.validate_pxsm_c64(zero_blob)

        # Non-finite input to packer rejected
        bad_params = list(params)
        bad_params[10] = math.nan
        with self.assertRaises(trainer.BinaryValidationError):
            trainer.pack_pxsm_c64(bad_params)

    def test_fpcine01_cartridge_exact_layout_and_checksum(self) -> None:
        hdr_samples = trainer._generate_synthetic_hdr_stats(seed=7, n_samples=64)
        specs = trainer.distill_four_cinematographer_lobes(hdr_samples)
        self.assertEqual(len(specs), 4)
        names = [s.name for s in specs]
        self.assertEqual(
            names,
            [
                "alpine_daylight",
                "coastal_golden_hour",
                "tungsten_low_key",
                "night_anamorphic",
            ],
        )
        seen_hashes = set()
        for spec in specs:
            blob = trainer.pack_fpcine01_cartridge(spec)
            self.assertEqual(len(blob), 12_432)
            self.assertLessEqual(len(blob), 16_384)
            rep = trainer.validate_fpcine01_cartridge(blob)
            self.assertEqual(rep.name, spec.name)
            self.assertEqual(rep.stock_id, spec.stock_id)
            seen_hashes.add(rep.sha256)

            # Flip 1 byte in LUT -> checksum mismatch must be caught
            flipped = bytearray(blob)
            flipped[200] ^= 0x01
            with self.assertRaises(trainer.BinaryValidationError):
                trainer.validate_fpcine01_cartridge(bytes(flipped))

        # All 4 cinematographer stocks must be distinct
        self.assertEqual(len(seen_hashes), 4)


class TestSmokeTestPipeline(unittest.TestCase):
    def test_deterministic_smoke_test_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            out1 = pathlib.Path(tmp1)
            out2 = pathlib.Path(tmp2)
            m1 = trainer.run_training_pipeline(
                ledger_path=None,
                datasets=["hdr-gs", "wildrelight", "s2r-hdr"],
                input_paths=[],
                out_dir=out1,
                device_req="cpu",
                steps=4,
                seed=123,
                lr=1e-2,
                smoke_test=True,
            )
            m2 = trainer.run_training_pipeline(
                ledger_path=None,
                datasets=["hdr-gs", "wildrelight", "s2r-hdr"],
                input_paths=[],
                out_dir=out2,
                device_req="cpu",
                steps=4,
                seed=123,
                lr=1e-2,
                smoke_test=True,
            )
            # Strict determinism across runs
            self.assertEqual(m1["pixsoma_c64"]["sha256"], m2["pixsoma_c64"]["sha256"])
            self.assertEqual(m1["cinematographer_lobes"], m2["cinematographer_lobes"])
            self.assertLess(m1["loss_final"], m1["loss_initial"])
            self.assertEqual(m1["pixsoma_c64"]["bytes"], 47_444)
            self.assertEqual(m1["pixsoma_c64"]["non_finite"], 0)
            self.assertEqual(len(m1["cinematographer_lobes"]), 4)

            # Manifest file on disk matches return value
            manifest_disk = json.loads((out1 / "training_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest_disk["pixsoma_c64"]["sha256"], m1["pixsoma_c64"]["sha256"])
            self.assertTrue((out1 / "pixsoma_c64_fp16.bin").is_file())
            for lobe in m1["cinematographer_lobes"]:
                self.assertEqual(lobe["bytes"], 12_432)
                self.assertTrue((out1 / lobe["file"]).is_file())


if __name__ == "__main__":
    unittest.main()
