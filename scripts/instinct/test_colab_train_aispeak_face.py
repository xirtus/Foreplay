#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Unit tests for colab_train_aispeak_face.py (license firewall, FPFACE01 v2, LOSO CV)."""

from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock
import zipfile

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import colab_train_aispeak_face as mod  # noqa: E402


class TestLicenseFirewall(unittest.TestCase):
    def test_allowlisted_datasets_pass(self) -> None:
        spec1 = mod.validate_dataset_license(
            "AI-SPEAK",
            "CC-BY-4.0",
            "https://zenodo.org/api/records/20310208",
        )
        self.assertEqual(spec1["license"], "CC-BY-4.0")

        spec2 = mod.validate_dataset_license(
            "sanjuhs/audio-to-blendshapes-longer-dataset",
            "MIT",
            "https://huggingface.co/api/datasets/sanjuhs/audio-to-blendshapes-longer-dataset",
        )
        self.assertEqual(spec2["license"], "MIT")

    def test_blocked_datasets_hard_rejected(self) -> None:
        blocked_names = [
            "Multiface",
            "CASME-II",
            "VOCASET",
            "MEAD",
            "RAVDESS",
            "CORE4D",
            "InterHuman",
            "custom-nc-faces",
        ]
        for name in blocked_names:
            with self.subTest(dataset=name):
                with self.assertRaises(ValueError):
                    mod.validate_dataset_license(name, "CC-BY-4.0")

    def test_non_commercial_licenses_rejected(self) -> None:
        for lic in ("CC-BY-NC-4.0", "CC-BY-NC-SA-4.0", "non-commercial", "by-nc"):
            with self.subTest(license=lic):
                with self.assertRaises(ValueError):
                    mod.validate_dataset_license(
                        "AI-SPEAK",
                        lic,
                        "https://zenodo.org/api/records/20310208",
                    )

    def test_benign_nc_substrings_not_false_blocked(self) -> None:
        for benign in ("blendshape_confidence.csv", "sync_inference_v1.json", "benchmark"):
            with self.subTest(text=benign):
                self.assertIsNone(mod.has_blocked_token(benign))

    def test_path_traversal_and_bad_hosts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            mod.validate_safe_relpath("../secret.csv")
        with self.assertRaises(ValueError):
            mod.validate_safe_relpath("/etc/passwd")
        with self.assertRaises(ValueError):
            mod.validate_dataset_license(
                "AI-SPEAK",
                "CC-BY-4.0",
                "https://evil.example.com/20310208",
            )


class TestFpface01BinaryContract(unittest.TestCase):
    def test_exact_v2_layout_and_roundtrip(self) -> None:
        sources = "synthetic_arkit_benchmark_fallback"
        tau_s = 0.085
        in_mean = [0.05 * i for i in range(16)]
        in_std = [0.5 + 0.05 * i for i in range(16)]
        w1 = [0.001 * ((i % 13) - 6) for i in range(48 * 16)]
        b1 = [0.01 * ((i % 5) - 2) for i in range(48)]
        w2 = [0.0005 * ((i % 11) - 5) for i in range(65 * 48)]
        b2 = [0.002 * ((i % 7) - 3) for i in range(65)]
        channel_tau_s = [0.02 + 0.01 * i for i in range(65)]

        blob = mod.pack_fpface01_bytes(
            sources=sources,
            tau_s=tau_s,
            in_mean=in_mean,
            in_std=in_std,
            w1=w1,
            b1=b1,
            w2=w2,
            b2=b2,
            channel_tau_s=channel_tau_s,
        )

        # Exact wire size: 8 magic + 1 ver + 4 src_len + src + 4099 * 4 floats
        expected_len = 8 + 1 + 4 + len(sources.encode("utf-8")) + 4099 * 4
        self.assertEqual(len(blob), expected_len)
        self.assertEqual(blob[:8], b"FPFACE01")
        self.assertEqual(blob[8], 2)
        (src_len,) = struct.unpack_from("<I", blob, 9)
        self.assertEqual(src_len, len(sources.encode("utf-8")))

        decoded = mod.parse_fpface01_bytes(blob)
        self.assertEqual(decoded["version"], 2)
        self.assertEqual(decoded["sources"], sources)
        self.assertAlmostEqual(decoded["tau_s"], tau_s, places=5)
        self.assertEqual(len(decoded["in_mean"]), 16)
        self.assertEqual(len(decoded["in_std"]), 16)
        self.assertEqual(len(decoded["w1"]), 48 * 16)
        self.assertEqual(len(decoded["b1"]), 48)
        self.assertEqual(len(decoded["w2"]), 65 * 48)
        self.assertEqual(len(decoded["b2"]), 65)
        self.assertEqual(len(decoded["channel_tau_s"]), 65)
        for t in decoded["channel_tau_s"]:
            self.assertGreaterEqual(t, 0.02)
            self.assertLessEqual(t, 1.5)

    def test_rejects_bad_payloads(self) -> None:
        base_kwargs = dict(
            sources="test",
            tau_s=0.065,
            in_mean=[0.0] * 16,
            in_std=[1.0] * 16,
            w1=[0.0] * (48 * 16),
            b1=[0.0] * 48,
            w2=[0.0] * (65 * 48),
            b2=[0.0] * 65,
            channel_tau_s=[0.065] * 65,
        )
        valid = mod.pack_fpface01_bytes(**base_kwargs)
        with self.assertRaises(ValueError):
            mod.parse_fpface01_bytes(valid + b"\x00")
        with self.assertRaises(ValueError):
            mod.parse_fpface01_bytes(valid[:-4])
        with self.assertRaises(ValueError):
            mod.parse_fpface01_bytes(b"BADMAGIC" + valid[8:])

        bad_std = dict(base_kwargs, in_std=[0.0] * 16)
        with self.assertRaises(ValueError):
            mod.pack_fpface01_bytes(**bad_std)

        bad_tau = dict(base_kwargs, channel_tau_s=[math.nan] * 65)
        with self.assertRaises(ValueError):
            mod.pack_fpface01_bytes(**bad_tau)

    def test_bipolar_channel_mask_matches_rust(self) -> None:
        expected = {52, 53, 54, 55, 59, 61, 62, 63, 64}
        actual = {i for i in range(65) if mod.is_bipolar_channel(i)}
        self.assertEqual(actual, expected)

    def test_arkit_mapping_matches_rust_conventions(self) -> None:
        st = mod.arkit_pairs_to_face_muscle_state(
            {
                "eyeLookOutLeft": 0.7,
                "eyeLookInLeft": 0.2,
                "eyeLookInRight": 0.6,
                "eyeLookOutRight": 0.1,
                "jawLeft": 0.5,
                "jawRight": 0.1,
                "noseSneerLeft": 0.8,
                "mouthPressLeft": 0.6,
                "mouthClose": 0.96,
                "mouthRollLower": 0.85,
                "tongueOut": 0.4,
            }
        )
        self.assertAlmostEqual(st[52], 0.5, places=5)
        self.assertAlmostEqual(st[53], 0.5, places=5)
        self.assertAlmostEqual(st[59], 0.4, places=5)
        self.assertAlmostEqual(st[48], 0.8 * 0.45, places=5)
        self.assertAlmostEqual(st[42], 0.6 * 0.35, places=5)
        self.assertAlmostEqual(st[44], 0.96, places=5)
        self.assertAlmostEqual(st[45], 0.96, places=5)
        self.assertAlmostEqual(st[38], 0.85, places=5)
        self.assertAlmostEqual(st[39], 0.85, places=5)
        self.assertAlmostEqual(st[62], 0.4, places=5)


class TestDryRunPipelineAndLosoCv(unittest.TestCase):
    def test_dry_run_produces_valid_model_and_honest_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            metrics = mod.run_training_pipeline(
                gpu=False,
                epochs=40,
                out_dir=tmp,
                dry_run_unit_test=True,
                seed=20270102,
            )

            model_path = Path(tmp) / "face_w5.fpface01"
            metrics_path = Path(tmp) / "face_metrics.json"
            self.assertTrue(model_path.exists())
            self.assertTrue(metrics_path.exists())

            blob = model_path.read_bytes()
            self.assertEqual(hashlib.sha256(blob).hexdigest(), metrics["sha256"])

            decoded = mod.parse_fpface01_bytes(blob)
            self.assertEqual(decoded["version"], 2)
            self.assertEqual(decoded["sources"], "synthetic_arkit_benchmark_fallback")
            self.assertGreaterEqual(decoded["tau_s"], 0.02)
            self.assertLessEqual(decoded["tau_s"], 1.5)
            for t in decoded["channel_tau_s"]:
                self.assertGreaterEqual(t, 0.02)
                self.assertLessEqual(t, 1.5)

            loaded_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            self.assertEqual(len(loaded_metrics["loso_folds"]), 5)
            self.assertEqual(len(loaded_metrics["loss_curve"]), 40)
            self.assertLess(
                loaded_metrics["loss_curve"][-1],
                loaded_metrics["loss_curve"][0],
            )
            self.assertTrue(loaded_metrics["dataset_provenance"]["is_synthetic_fallback"])
            self.assertEqual(
                loaded_metrics["dataset_provenance"]["dataset_id"],
                "synthetic_arkit_benchmark_fallback",
            )
            self.assertEqual(
                loaded_metrics["dataset_provenance"]["speaker_count"],
                5,
            )
            self.assertGreater(loaded_metrics["elapsed_s"], 0.0)
            self.assertEqual(
                loaded_metrics["beats_blend"],
                loaded_metrics["instinct_mae"] < loaded_metrics["blend_mae"],
            )
            self.assertGreater(loaded_metrics["instinct_pearson_r"], 0.5)
            self.assertGreater(loaded_metrics["bilabial_seal_rate"], 0.5)


class TestHardeningGuards(unittest.TestCase):
    def test_std_floor_guard_compute_stats_and_numpy(self) -> None:
        # Feature 0 has std=5e-4 (between old 1e-4 and new 1e-3) -> must fall back to 1.0.
        # Feature 1 has std=5e-3 (> 1e-3) -> must keep real std.
        row_a = [0.0] * mod.FACE_CONTEXT_DIM
        row_b = [0.0] * mod.FACE_CONTEXT_DIM
        row_b[0] = 0.001
        row_b[1] = 0.01
        _, std = mod._compute_stats([row_a, row_b])
        self.assertEqual(std[0], 1.0)
        self.assertAlmostEqual(std[1], 0.005, places=6)

        if mod._np is not None:
            samples = [
                {
                    "subject": "s0",
                    "ctx": row_a,
                    "target": [0.0] * mod.FACE_MUSCLE_CHANNELS,
                    "tag": "neutral",
                },
                {
                    "subject": "s0",
                    "ctx": row_b,
                    "target": [0.0] * mod.FACE_MUSCLE_CHANNELS,
                    "tag": "neutral",
                },
            ]
            model, _, _ = mod._train_numpy(samples, epochs=1, seed=7)
            self.assertEqual(model["in_std"][0], 1.0)
            self.assertAlmostEqual(model["in_std"][1], 0.005, places=6)

    def _zenodo_meta(self, key: str, url: str, size: int = 128) -> bytes:
        return json.dumps(
            {
                "metadata": {"title": "AI-SPEAK corpus", "license": {"id": "cc-by-4.0"}},
                "files": [{"key": key, "size": size, "links": {"self": url}}],
            }
        ).encode("utf-8")

    def test_zenodo_revalidates_file_url_host_and_blocked_tokens(self) -> None:
        bad_cases = [
            ("data.csv", "https://evil.example.com/20310208/data.csv"),
            ("data.csv", "http://zenodo.org/api/records/20310208/files/data.csv/content"),
            ("data.csv", "https://zenodo.org/api/records/20310208/files/mead_data.csv/content"),
        ]
        for key, bad_url in bad_cases:
            with self.subTest(url=bad_url):
                meta = self._zenodo_meta(key, bad_url)
                with mock.patch.object(mod, "_http_get_bytes", return_value=meta) as mget:
                    with tempfile.TemporaryDirectory() as tmp:
                        with self.assertRaises(ValueError):
                            mod._try_fetch_ai_speak_zenodo(Path(tmp))
                    self.assertEqual(mget.call_count, 1)

    def test_zenodo_caps_uncompressed_zip_member_size(self) -> None:
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("spk1/face.csv", "a" * 129)
        zip_bytes = zip_buf.getvalue()
        file_url = "https://zenodo.org/api/records/20310208/files/pack.zip/content"
        meta = self._zenodo_meta("pack.zip", file_url, size=len(zip_bytes))

        def fake_get(url: str, *, max_bytes: int, timeout_s: float = 20.0) -> bytes:
            return meta if url == mod.AI_SPEAK_ZENODO_API_URL else zip_bytes

        with mock.patch.object(mod, "MAX_MEMBER_BYTES", 128):
            with mock.patch.object(mod, "_http_get_bytes", side_effect=fake_get):
                with tempfile.TemporaryDirectory() as tmp:
                    with self.assertRaisesRegex(ValueError, "size cap"):
                        mod._try_fetch_ai_speak_zenodo(Path(tmp))

    def _arkit_csv_bytes(self, n_rows: int) -> bytes:
        header = ",".join(mod.ARKIT_52_NAMES)
        row = ",".join(["0.1"] * len(mod.ARKIT_52_NAMES))
        return ("\n".join([header] + [row] * n_rows) + "\n").encode("utf-8")

    def test_zenodo_requires_multiple_subjects_and_keeps_fetching_past_5000(self) -> None:
        url1 = "https://zenodo.org/api/records/20310208/files/subj_a.csv/content"
        url2 = "https://zenodo.org/api/records/20310208/files/subj_b.csv/content"
        csv_60 = self._arkit_csv_bytes(60)
        csv_5000 = self._arkit_csv_bytes(5000)

        # Single subject with >= 50 frames must be rejected (None).
        meta_one = self._zenodo_meta("subj_a.csv", url1, size=len(csv_60))
        with mock.patch.object(
            mod,
            "_http_get_bytes",
            side_effect=lambda u, **_kw: meta_one if u == mod.AI_SPEAK_ZENODO_API_URL else csv_60,
        ):
            with tempfile.TemporaryDirectory() as tmp:
                self.assertIsNone(mod._try_fetch_ai_speak_zenodo(Path(tmp)))

        # First file reaches 5000 samples from one subject -> must continue to fetch subject 2.
        # Zenodo sorts candidate files by metadata `size`; give subj_a a smaller size so it
        # is guaranteed to be processed first.
        meta_two = json.dumps(
            {
                "metadata": {"title": "AI-SPEAK corpus", "license": {"id": "cc-by-4.0"}},
                "files": [
                    {"key": "subj_a.csv", "size": 100, "links": {"self": url1}},
                    {"key": "subj_b.csv", "size": 200, "links": {"self": url2}},
                ],
            }
        ).encode("utf-8")
        responses = {
            mod.AI_SPEAK_ZENODO_API_URL: meta_two,
            url1: csv_5000,
            url2: csv_60,
        }
        with mock.patch.object(mod, "_http_get_bytes", side_effect=lambda u, **_kw: responses[u]):
            with tempfile.TemporaryDirectory() as tmp:
                res = mod._try_fetch_ai_speak_zenodo(Path(tmp))
        self.assertIsNotNone(res)
        samples, prov = res
        self.assertEqual(prov["speaker_count"], 2)
        self.assertEqual(prov["frame_count"], 5060)
        self.assertEqual(len(mod.build_loso_folds(samples, max_folds=5)), 2)

        # Single file with >= 5000 samples from only one subject must still return None.
        meta_big_one = self._zenodo_meta("subj_a.csv", url1, size=len(csv_5000))
        with mock.patch.object(
            mod,
            "_http_get_bytes",
            side_effect=lambda u, **_kw: meta_big_one if u == mod.AI_SPEAK_ZENODO_API_URL else csv_5000,
        ):
            with tempfile.TemporaryDirectory() as tmp:
                self.assertIsNone(mod._try_fetch_ai_speak_zenodo(Path(tmp)))

    def test_hf_loader_requires_multiple_subjects_and_keeps_fetching_past_5000(self) -> None:
        url1 = f"https://huggingface.co/datasets/{mod.SANJUHS_HF_REPO_ID}/resolve/main/subj_a.csv"
        url2 = f"https://huggingface.co/datasets/{mod.SANJUHS_HF_REPO_ID}/resolve/main/subj_b.csv"
        csv_60 = self._arkit_csv_bytes(60)
        csv_5000 = self._arkit_csv_bytes(5000)

        def _hf_meta(files: list[str]) -> bytes:
            return json.dumps(
                {
                    "cardData": {"license": "mit"},
                    "siblings": [{"rfilename": f} for f in files],
                }
            ).encode("utf-8")

        # Single subject with >= 50 frames must be rejected (None).
        one_meta = _hf_meta(["subj_a.csv"])
        with mock.patch.object(
            mod,
            "_http_get_bytes",
            side_effect=lambda u, **_kw: one_meta if u == mod.SANJUHS_HF_API_URL else csv_60,
        ):
            self.assertIsNone(mod._try_fetch_sanjuhs_hf())

        # First file hits 5000 samples from one subject -> must fetch second file for LOSO.
        two_meta = _hf_meta(["subj_a.csv", "subj_b.csv"])
        responses = {
            mod.SANJUHS_HF_API_URL: two_meta,
            url1: csv_5000,
            url2: csv_60,
        }
        with mock.patch.object(mod, "_http_get_bytes", side_effect=lambda u, **_kw: responses[u]):
            res = mod._try_fetch_sanjuhs_hf()
        self.assertIsNotNone(res)
        samples, prov = res
        self.assertEqual(prov["speaker_count"], 2)
        self.assertEqual(prov["frame_count"], 5060)
        self.assertEqual(len(mod.build_loso_folds(samples, max_folds=5)), 2)

        # Budget exhausted with only 1 subject -> must return None (not crash LOSO).
        with mock.patch.object(mod, "_http_get_bytes", side_effect=lambda u, **_kw: responses[u]):
            self.assertIsNone(mod._try_fetch_sanjuhs_hf(budget_bytes=len(csv_5000)))

        # load_dataset falls back cleanly when both fetchers reject single-subject data.
        with (
            mock.patch.object(mod, "_try_fetch_ai_speak_zenodo", return_value=None),
            mock.patch.object(mod, "_try_fetch_sanjuhs_hf", return_value=None),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                fb_samples, _, fb_prov = mod.load_dataset(
                    gpu=True, dry_run_unit_test=False, work_dir=Path(tmp)
                )
        self.assertTrue(fb_prov["is_synthetic_fallback"])
        self.assertIn("at least 2 subjects", fb_prov["fallback_reason"])
        self.assertGreaterEqual(len(mod.build_loso_folds(fb_samples, max_folds=5)), 2)


if __name__ == "__main__":
    unittest.main()
