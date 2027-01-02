#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Offline unit tests for scripts/instinct/colab_train_fpinst10_pae.py."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import colab_train_fpinst10_pae as trainer


class ColabTrainFpinst10PaeTests(unittest.TestCase):
    def test_license_firewall_blocks_ac02_and_non_mit(self) -> None:
        base_entry = {
            "id": "move/WalkForward",
            "en": "Walk forward",
            "bvh": "BVH/move/WalkForward.bvh",
            "json": "JSON/move/WalkForward.json",
            "same_body_as": "",
            "sha256_bvh": "a" * 64,
            "license": "MIT",
        }
        trainer.assert_mit_ajian_entry(base_entry)

        bad_cases = [
            {"id": "AC02/Idle"},
            {"bvh": "BVH/AC02/Walk.bvh"},
            {"json": "JSON/ajian-character/rig.json"},
            {"bvh": "Start.html"},
            {"same_body_as": "AC02/base"},
            {"license": "CC-BY-NC-4.0"},
            {"license": "GPL-3.0"},
            {"en": "copyleft dance motion"},
            {"sha256_bvh": "bad"},
        ]
        for patch in bad_cases:
            entry = dict(base_entry)
            entry.update(patch)
            with self.assertRaises(ValueError, msg=f"expected block for {patch}"):
                trainer.assert_mit_ajian_entry(entry)

        with self.assertRaises(ValueError):
            trainer.check_bvh_text_license("# License: CC-BY-NC 4.0\nHIERARCHY\n", "bad.bvh")
        with self.assertRaises(ValueError):
            trainer.check_bvh_text_license("# Source: AC02/character\nHIERARCHY\n", "bad.bvh")

    def test_fetch_and_load_ajian_clips_skips_blocked_rows_per_row(self) -> None:
        good_bvh = trainer.make_synthetic_bvh_text(frames=64, fps=30.0).encode("utf-8")
        good_sha = hashlib.sha256(good_bvh).hexdigest()
        header = (
            "ID,EN,简体中文,日本語,featured,frames,seconds,sameBodyAs,"
            "json,bvh,SHA256 JSON,SHA256 BVH,license\n"
        )
        mixed_csv = header + (
            f"AC02/Idle,Idle,,,0,60,2.0,,JSON/AC02/Idle.json,BVH/AC02/Idle.bvh,,{good_sha},MIT\n"
            f"char/Rig,Rig,,,0,60,2.0,,JSON/ajian-character/rig.json,BVH/char/rig.bvh,,{good_sha},MIT\n"
            f"start,Start,,,0,60,2.0,,,start.html,,{good_sha},MIT\n"
            f"move/NC,NC,,,0,60,2.0,,JSON/move/NC.json,BVH/move/NC.bvh,,{good_sha},CC-BY-NC-4.0\n"
            f"move/WalkOk,Walk ok,,,1,64,2.1,,JSON/move/WalkOk.json,BVH/move/WalkOk.bvh,,{good_sha},MIT\n"
        )

        allowed, total, skipped = trainer.parse_and_filter_ajian_csv(mixed_csv)
        self.assertEqual(total, 5)
        self.assertEqual(skipped, 4)
        self.assertEqual([e["id"] for e in allowed], ["move/WalkOk"])

        # End-to-end through fetch_and_load_ajian_clips with mocked HTTP index & downloader.
        class _FakeResp:
            def __init__(self, body: bytes) -> None:
                self._body = body

            def read(self) -> bytes:
                return self._body

            def __enter__(self) -> "_FakeResp":
                return self

            def __exit__(self, *_args: object) -> bool:
                return False

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            bvh_path = cache_dir / "ajian_bvh" / "BVH" / "move" / "WalkOk.bvh"
            bvh_path.parent.mkdir(parents=True, exist_ok=True)
            bvh_path.write_bytes(good_bvh)

            def fake_download(entries: list[dict], _out_dir: Path) -> list[dict]:
                self.assertEqual([e["id"] for e in entries], ["move/WalkOk"])
                rec = dict(entries[0])
                rec["local_bvh_path"] = str(bvh_path)
                return [rec]

            with (
                mock.patch.object(
                    trainer.urllib.request,
                    "urlopen",
                    return_value=_FakeResp(mixed_csv.encode("utf-8")),
                ),
                mock.patch.object(trainer.fam, "download_bvh_entries", side_effect=fake_download),
            ):
                train_clips, holdout_ids = trainer.fetch_and_load_ajian_clips(4, cache_dir)
                self.assertEqual(len(train_clips), 1)
                self.assertEqual(train_clips[0].clip_id, "move/WalkOk")
                self.assertEqual(holdout_ids, [])

        # Fail closed when zero commercial-safe MIT rows remain.
        blocked_only_csv = header + (
            f"AC02/Idle,Idle,,,0,60,2.0,,JSON/AC02/Idle.json,BVH/AC02/Idle.bvh,,{good_sha},MIT\n"
            f"doc/start,Start,,,0,60,2.0,,,start.html,,{good_sha},MIT\n"
        )
        with self.assertRaises(RuntimeError):
            trainer.parse_and_filter_ajian_csv(blocked_only_csv)
        with mock.patch.object(
            trainer.urllib.request,
            "urlopen",
            return_value=_FakeResp(blocked_only_csv.encode("utf-8")),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(RuntimeError):
                    trainer.fetch_and_load_ajian_clips(4, Path(tmp))

    def test_dual_batch_style_rotation_covers_all_styles_per_epoch(self) -> None:
        style_names = list(trainer.STYLE_PROFILES.keys())
        self.assertEqual(len(style_names), 8)
        dual_bs = 32
        for ep in range(4):
            seen = [
                trainer.select_dual_batch_style(ep, i // dual_bs, style_names)
                for i in range(0, dual_bs * len(style_names), dual_bs)
            ]
            self.assertEqual(
                len(set(seen)),
                len(style_names),
                f"epoch {ep} did not rotate across all styles: {seen}",
            )
            self.assertEqual(set(seen), set(style_names))
        with self.assertRaises(ValueError):
            trainer.select_dual_batch_style(0, 0, [])

    def test_grad_scaler_guarded_for_cuda_only(self) -> None:
        src = Path(trainer.__file__).read_text(encoding="utf-8")
        self.assertIn(
            'scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if device.type == "cuda" else None',
            src,
        )
        self.assertNotIn('torch.amp.GradScaler("cuda", enabled=False)', src)

    def test_zero_variance_normalization_guards(self) -> None:
        rows = [[5.0, 0.0, 2.0], [5.0, 0.0002, 4.0], [5.0, 0.0001, 6.0]]
        pae_mean, pae_std, pae_guarded = trainer.compute_pae_norm(rows)
        self.assertAlmostEqual(pae_mean[0], 5.0)
        self.assertEqual(pae_std[0], 1.0)
        self.assertEqual(pae_std[1], 1.0)
        self.assertGreater(pae_std[2], 1.0)
        self.assertEqual(pae_guarded, 2)

        dual_mean, dual_scale, dual_guarded = trainer.compute_dual_norm(rows)
        self.assertAlmostEqual(dual_mean[0], 5.0)
        self.assertEqual(dual_scale[0], 1.0)
        self.assertEqual(dual_scale[1], 1.0)
        self.assertAlmostEqual(dual_scale[2], 1.0 / pae_std[2], places=6)
        self.assertEqual(dual_guarded, 2)

    def test_bvh_parse_and_retarget_shapes(self) -> None:
        text = trainer.make_synthetic_bvh_text(frames=64, fps=30.0)
        clip = trainer.parse_bvh_text(text, clip_id="synthetic/test_walk")
        self.assertEqual(len(clip.raw_joint_names), 23)
        self.assertEqual(clip.raw_joint_names[0], "Hips")

        root_idx, mapping = trainer.map_canonical_joints(clip.raw_joint_names)
        self.assertEqual(root_idx, 0)
        for jname in trainer.CANONICAL_JOINTS:
            self.assertIsNotNone(mapping[jname], f"missing mapping for {jname}")

        prep = trainer.retarget_bvh_clip(clip)
        self.assertGreaterEqual(len(prep.x96), 60)
        self.assertEqual(len(prep.x96[0]), 96)
        self.assertEqual(len(prep.pose132[0]), 132)
        self.assertEqual(len(prep.aux4[0]), 4)
        self.assertEqual(len(prep.pae27[0]), 27)
        for row in prep.x96:
            self.assertTrue(all(math.isfinite(v) for v in row))

    def test_missing_joints_stay_identity_without_duplicating_parent_rotations(self) -> None:
        # Skeleton missing Spine2, Chest, Neck2, LeftToeBase, RightToeBase,
        # and using plain "Neck" (which previously collided with Neck2 aliases).
        bvh_text = """HIERARCHY
ROOT Hips
{
  OFFSET 0.0 95.0 0.0
  CHANNELS 6 Xposition Yposition Zposition Xrotation Yrotation Zrotation
  JOINT Spine1
  {
    OFFSET 0.0 15.0 0.0
    CHANNELS 3 Xrotation Yrotation Zrotation
    JOINT Neck
    {
      OFFSET 0.0 30.0 0.0
      CHANNELS 3 Xrotation Yrotation Zrotation
      JOINT Head
      {
        OFFSET 0.0 15.0 0.0
        CHANNELS 3 Xrotation Yrotation Zrotation
        End Site
        {
          OFFSET 0.0 10.0 0.0
        }
      }
    }
  }
  JOINT LeftFoot
  {
    OFFSET -10.0 -90.0 0.0
    CHANNELS 3 Xrotation Yrotation Zrotation
    End Site
    {
      OFFSET 0.0 0.0 15.0
    }
  }
  JOINT RightFoot
  {
    OFFSET 10.0 -90.0 0.0
    CHANNELS 3 Xrotation Yrotation Zrotation
    End Site
    {
      OFFSET 0.0 0.0 15.0
    }
  }
}
MOTION
Frames: 4
Frame Time: 0.0333333
0 95 0 0 0 0 25 0 0 20 0 0 5 0 0 30 0 0 -30 0 0
0 95 0 0 0 0 25 0 0 20 0 0 5 0 0 30 0 0 -30 0 0
0 95 0 0 0 0 25 0 0 20 0 0 5 0 0 30 0 0 -30 0 0
0 95 0 0 0 0 25 0 0 20 0 0 5 0 0 30 0 0 -30 0 0
"""
        clip = trainer.parse_bvh_text(bvh_text, clip_id="synthetic/sparse_skel")
        _, mapping = trainer.map_canonical_joints(clip.raw_joint_names)

        absent = ("Spine2", "Chest", "Neck2", "LeftToeBase", "RightToeBase")
        for jname in absent:
            self.assertIsNone(mapping[jname], f"{jname} should remain unmapped")
        for jname in ("Spine1", "Neck1", "Head", "LeftFoot", "RightFoot"):
            self.assertIsNotNone(mapping[jname], f"{jname} should be mapped")

        mapped_indices = [idx for idx in mapping.values() if idx is not None]
        self.assertEqual(
            len(mapped_indices),
            len(set(mapped_indices)),
            f"duplicate source joint indices in mapping: {mapping}",
        )

        prep = trainer.retarget_bvh_clip(clip)
        identity_6d = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        pose0 = prep.pose132[0]
        for jname in absent:
            off = trainer.CANONICAL_JOINTS.index(jname) * 6
            got = pose0[off : off + 6]
            for a, b in zip(got, identity_6d):
                self.assertAlmostEqual(a, b, places=6, msg=f"{jname} was not identity: {got}")

        for jname in ("Spine1", "Neck1", "LeftFoot", "RightFoot"):
            off = trainer.CANONICAL_JOINTS.index(jname) * 6
            got = pose0[off : off + 6]
            diff = max(abs(a - b) for a, b in zip(got, identity_6d))
            self.assertGreater(diff, 0.1, f"{jname} unexpectedly lost its rotation: {got}")

    def test_fppae001_exact_wire_format_and_rejections(self) -> None:
        enc_w = [0.01] * (64 * 27 * 15)
        enc_b = [0.0] * 64
        proj_w = [0.02] * (20 * 64)
        proj_b = [0.0] * 20
        blob = trainer.pack_fppae001(
            input_mean=[0.0] * 27,
            input_std=[1.0] * 27,
            enc_weight=enc_w,
            enc_bias=enc_b,
            proj_weight=proj_w,
            proj_bias=proj_b,
            metadata='{"unit":"test"}',
        )
        info = trainer.verify_fppae001_bytes(blob)
        self.assertEqual(info["channels"], 5)
        self.assertEqual(info["input_dim"], 27)
        self.assertEqual(info["window_frames"], 60)
        self.assertEqual(info["hidden_dim"], 64)
        self.assertEqual(info["kernel_size"], 15)
        self.assertEqual(info["sample_rate_hz"], 30.0)
        self.assertEqual(info["total_floats"], 27338)
        self.assertEqual(len(blob), 8 + 9 * 4 + len(b'{"unit":"test"}') + 27338 * 4)

        with self.assertRaises(ValueError):
            trainer.verify_fppae001_bytes(blob[:-1])
        with self.assertRaises(ValueError):
            trainer.verify_fppae001_bytes(blob + b"\x00")
        with self.assertRaises(ValueError):
            trainer.pack_fppae001(
                input_mean=[0.0] * 27,
                input_std=[0.0] * 27,
                enc_weight=enc_w,
                enc_bias=enc_b,
                proj_weight=proj_w,
                proj_bias=proj_b,
                metadata="{}",
            )
        with self.assertRaises(ValueError):
            trainer.pack_fppae001(
                input_mean=[math.nan] * 27,
                input_std=[1.0] * 27,
                enc_weight=enc_w,
                enc_bias=enc_b,
                proj_weight=proj_w,
                proj_bias=proj_b,
                metadata="{}",
            )

    def test_fpinst10_and_fpinstah_exact_wire_format_and_nan_rejection(self) -> None:
        in_dim, gru_h, n_gru = 96, 256, 2
        mlp_sizes = [96, 512, 512, 132]
        gh3 = 3 * gru_h
        ad_g = {
            "proj_in": [0.1] * (4 * 12),
            "gamma_basis": [0.05] * (4 * gru_h),
            "beta_basis": [0.02] * (4 * gru_h),
        }
        ad_m = {
            "proj_in": [0.1] * (4 * 12),
            "gamma_basis": [0.05] * (4 * 512),
            "beta_basis": [0.02] * (4 * 512),
        }
        kwargs = dict(
            in_dim=in_dim,
            gru_h=gru_h,
            n_gru=n_gru,
            mlp_sizes=mlp_sizes,
            sources="unit-test\n",
            metadata_json='{"phase_contact_aux":true}',
            mean=[0.0] * in_dim,
            scale=[1.0] * in_dim,
            g_fc_in=([0.01] * (gru_h * in_dim), [0.0] * gru_h),
            g_fc_mid=([0.01] * (gru_h * gru_h), [0.0] * gru_h),
            g_fc_aux=([0.01] * (4 * gru_h), [0.0] * 4),
            g_fc_pose=([0.01] * (132 * gru_h), [0.0] * 132),
            grus=[
                ([0.01] * (gh3 * gru_h), [0.01] * (gh3 * gru_h), [0.0] * gh3, [0.0] * gh3)
                for _ in range(n_gru)
            ],
            g_ads=[ad_g, ad_g],
            m_layers=[([0.01] * (lo * li), [0.0] * lo) for li, lo in zip(mlp_sizes[:-1], mlp_sizes[1:])],
            m_ads=[ad_m, ad_m],
            gate_logit=[0.0] * 132,
        )

        f32_blob = trainer.pack_fpinst_dual(is_f16=False, **kwargs)
        f16_blob = trainer.pack_fpinst_dual(is_f16=True, **kwargs)

        i32 = trainer.verify_fpinst_dual_bytes(f32_blob)
        i16 = trainer.verify_fpinst_dual_bytes(f16_blob)

        self.assertEqual(i32["magic"], "FPINST10")
        self.assertEqual(i32["flags"], 35)
        self.assertEqual(i16["magic"], "FPINSTAH")
        self.assertEqual(i16["flags"], 39)
        self.assertEqual(i32["total_payload_elems"], 1_307_728)
        self.assertEqual(i16["total_payload_elems"], 1_307_728)

        # Verify mean & scale stay f32 LE even in FPINSTAH header!
        header_end = 8 + 12 * 4 + 4 * 4
        src_len = struct.unpack_from("<I", f16_blob, header_end)[0]
        meta_off = header_end + 4 + src_len
        meta_len = struct.unpack_from("<I", f16_blob, meta_off)[0]
        norm_off = meta_off + 4 + meta_len
        mean0 = struct.unpack_from("<f", f16_blob, norm_off)[0]
        scale0 = struct.unpack_from("<f", f16_blob, norm_off + in_dim * 4)[0]
        self.assertEqual(mean0, 0.0)
        self.assertEqual(scale0, 1.0)

        # Reject missing phase_contact_aux=true
        bad_meta = dict(kwargs)
        bad_meta["metadata_json"] = '{"phase_contact_aux":false}'
        with self.assertRaises(ValueError):
            trainer.pack_fpinst_dual(is_f16=False, **bad_meta)

        # Reject NaN and f16 overflow
        bad_gate = dict(kwargs)
        bad_gate["gate_logit"] = [math.nan] + [0.0] * 131
        with self.assertRaises(ValueError):
            trainer.pack_fpinst_dual(is_f16=False, **bad_gate)

        overflow_gate = dict(kwargs)
        overflow_gate["gate_logit"] = [70000.0] + [0.0] * 131
        with self.assertRaises(ValueError):
            trainer.pack_fpinst_dual(is_f16=True, **overflow_gate)

    def test_dry_run_unit_test_cli_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "w5_out"
            rc = trainer.main(["--dry-run-unit-test", "--out-dir", str(out_dir)])
            self.assertEqual(rc, 0)

            pae_path = out_dir / "deepphase_w5.fppae001"
            f32_path = out_dir / "instinct_w5.fpinst10"
            f16_path = out_dir / "instinct_w5.fpinstah"
            metrics_path = out_dir / "fpinst10_metrics.json"
            for p in (pae_path, f32_path, f16_path, metrics_path):
                self.assertTrue(p.is_file(), f"missing output {p}")

            pae_bytes = pae_path.read_bytes()
            f32_bytes = f32_path.read_bytes()
            f16_bytes = f16_path.read_bytes()

            trainer.verify_fppae001_bytes(pae_bytes)
            trainer.verify_fpinst_dual_bytes(f32_bytes)
            trainer.verify_fpinst_dual_bytes(f16_bytes)

            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            self.assertEqual(
                metrics["sha256"]["deepphase_w5.fppae001"],
                hashlib.sha256(pae_bytes).hexdigest(),
            )
            self.assertEqual(
                metrics["sha256"]["instinct_w5.fpinst10"],
                hashlib.sha256(f32_bytes).hexdigest(),
            )
            self.assertEqual(
                metrics["sha256"]["instinct_w5.fpinstah"],
                hashlib.sha256(f16_bytes).hexdigest(),
            )
            self.assertGreater(metrics["clips_loaded"], 0)
            self.assertGreater(metrics["adapter_nonzero_norm"], 0.0)
            self.assertEqual(metrics["raw_joint_names_clip0"][0], "Hips")
            self.assertGreater(len(metrics["pae_loss_curve"]), 0)
            self.assertGreater(len(metrics["dual_loss_curve"]), 0)


if __name__ == "__main__":
    unittest.main()
