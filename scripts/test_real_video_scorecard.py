#!/usr/bin/env python3
"""Unit tests for scripts/real_video_scorecard.py."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_video_scorecard as rvs  # noqa: E402


def _save_png(path: Path, arr: np.ndarray) -> Path:
    Image.fromarray(arr.astype(np.uint8)).save(path)
    return path


def _save_pfm(path: Path, arr: np.ndarray, little_endian: bool = True) -> Path:
    h, w = arr.shape[:2]
    if arr.ndim == 3 and arr.shape[2] == 3:
        header = f"PF\n{w} {h}\n{-1.0 if little_endian else 1.0}\n".encode("ascii")
        data = np.flipud(arr).astype("<f4" if little_endian else ">f4")
    else:
        header = f"Pf\n{w} {h}\n{-1.0 if little_endian else 1.0}\n".encode("ascii")
        data = np.flipud(arr).astype("<f4" if little_endian else ">f4")
    path.write_bytes(header + data.tobytes())
    return path


class RealVideoScorecardTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        script = Path(__file__).resolve().parent / "real_video_scorecard.py"
        return subprocess.run(
            [sys.executable, str(script), *args],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_gate1_flicker_pass_and_ratio(self) -> None:
        before_dir = self.tmp / "before"
        after_dir = self.tmp / "after"
        before_dir.mkdir()
        after_dir.mkdir()
        for i in range(4):
            bv = 100 if i % 2 == 0 else 180
            av = 128 if i % 2 == 0 else 132
            _save_png(before_dir / f"f{i:02d}.png", np.full((16, 16, 3), bv, dtype=np.uint8))
            _save_png(after_dir / f"f{i:02d}.png", np.full((16, 16, 3), av, dtype=np.uint8))

        report = rvs.evaluate_scorecard(
            before_paths=rvs.collect_paths(before_dir),
            after_paths=rvs.collect_paths(after_dir),
        )
        fl = report["metrics"]["flicker"]
        self.assertEqual(fl["mode"], "sequence")
        self.assertLess(fl["flicker_rms"], 0.02)
        self.assertLess(fl["flicker_ratio"], 0.1)
        gate1 = next(g for g in report["gates"] if g["id"] == 1)
        self.assertEqual(gate1["status"], "PASS")

    def test_gate1_flicker_fail_regression(self) -> None:
        before_dir = self.tmp / "b_calm"
        after_dir = self.tmp / "a_wild"
        before_dir.mkdir()
        after_dir.mkdir()
        for i in range(4):
            bv = 128 + (i % 2) * 2
            av = 40 if i % 2 == 0 else 220
            _save_png(before_dir / f"f{i:02d}.png", np.full((16, 16, 3), bv, dtype=np.uint8))
            _save_png(after_dir / f"f{i:02d}.png", np.full((16, 16, 3), av, dtype=np.uint8))

        report = rvs.evaluate_scorecard(
            before_paths=rvs.collect_paths(before_dir),
            after_paths=rvs.collect_paths(after_dir),
        )
        self.assertGreater(report["metrics"]["flicker"]["flicker_ratio"], 10.0)
        gate1 = next(g for g in report["gates"] if g["id"] == 1)
        self.assertEqual(gate1["status"], "FAIL")

    def test_gate2_ghost_err_with_ref_and_static_sequence(self) -> None:
        base = np.full((24, 24, 3), 100, dtype=np.uint8)
        ref = _save_png(self.tmp / "ref.png", base)
        same = _save_png(self.tmp / "same.png", base)
        rep_ok = rvs.evaluate_scorecard(seq_paths=[same], ref_path=ref)
        self.assertEqual(rep_ok["metrics"]["ghost_err"]["max"], 0.0)
        self.assertEqual(next(g for g in rep_ok["gates"] if g["id"] == 2)["status"], "PASS")

        ghosted = base.copy()
        ghosted[8:12, 8:12] = 240
        ghost_p = _save_png(self.tmp / "ghost.png", ghosted)
        rep_fail = rvs.evaluate_scorecard(seq_paths=[ghost_p], ref_path=ref)
        self.assertGreater(rep_fail["metrics"]["ghost_err"]["max"], 0.5)
        self.assertEqual(next(g for g in rep_fail["gates"] if g["id"] == 2)["status"], "FAIL")

        f0 = _save_png(self.tmp / "s0.png", base)
        f1 = _save_png(self.tmp / "s1.png", ghosted)
        f2 = _save_png(self.tmp / "s2.png", base)
        rep_seq = rvs.evaluate_scorecard(seq_paths=[f0, f1, f2])
        self.assertEqual(rep_seq["metrics"]["ghost_err"]["mode"], "static_region")
        self.assertGreater(rep_seq["metrics"]["ghost_err"]["max"], 0.5)

    def test_gate2_static_region_na_when_all_pixels_move(self) -> None:
        m0 = _save_png(self.tmp / "m0.png", np.full((16, 16, 3), 0, dtype=np.uint8))
        m1 = _save_png(self.tmp / "m1.png", np.full((16, 16, 3), 128, dtype=np.uint8))
        m2 = _save_png(self.tmp / "m2.png", np.full((16, 16, 3), 255, dtype=np.uint8))
        rep = rvs.evaluate_scorecard(seq_paths=[m0, m1, m2])
        gh = rep["metrics"]["ghost_err"]
        self.assertEqual(gh["mode"], "static_region_na")
        self.assertEqual(gh["static_pixels"], 0)
        gate2 = next(g for g in rep["gates"] if g["id"] == 2)
        self.assertEqual(gate2["status"], "SKIP")

    def test_compute_flicker_streams_without_sequence_diff_list(self) -> None:
        frames = []
        for i in range(4):
            arr = np.full((8, 8, 3), i * 0.25, dtype=np.float32)
            frames.append(
                rvs.LoadedFrame(
                    path=Path(f"f{i}.png"),
                    rgb=arr,
                    raw=arr,
                    source_dtype="float32",
                    is_float=True,
                    non_finite_count=0,
                    non_finite_mode="none",
                )
            )
        res = rvs.compute_flicker(frames)
        self.assertEqual(res["mode"], "sequence")
        self.assertEqual(res["frame_pairs"], 3)
        self.assertAlmostEqual(res["flicker_rms"], 0.25, places=6)
        self.assertAlmostEqual(res["temporal_mad"], 0.25, places=6)

    def test_gate3_luma_stability_pumping_detection(self) -> None:
        calm = [_save_png(self.tmp / f"c{i}.png", np.full((12, 12, 3), 120 + i, dtype=np.uint8)) for i in range(5)]
        rep_ok = rvs.evaluate_scorecard(seq_paths=calm)
        self.assertEqual(rep_ok["metrics"]["luma_stability"]["exposure_reversals"], 0)
        self.assertEqual(next(g for g in rep_ok["gates"] if g["id"] == 3)["status"], "PASS")

        vals = [60, 210, 60, 210, 60]
        pump = [_save_png(self.tmp / f"p{i}.png", np.full((12, 12, 3), v, dtype=np.uint8)) for i, v in enumerate(vals)]
        rep_fail = rvs.evaluate_scorecard(seq_paths=pump)
        self.assertEqual(rep_fail["metrics"]["luma_stability"]["exposure_reversals"], 3)
        self.assertGreater(rep_fail["metrics"]["luma_stability"]["cv"], 0.4)
        self.assertEqual(next(g for g in rep_fail["gates"] if g["id"] == 3)["status"], "FAIL")

    def test_gate4_halo_clean_step_vs_overshoot_ring(self) -> None:
        clean = np.full((32, 32, 3), 50, dtype=np.uint8)
        clean[:, 16:] = 200
        rep_clean = rvs.evaluate_scorecard(seq_paths=[_save_png(self.tmp / "clean.png", clean)])
        self.assertEqual(rep_clean["metrics"]["halo"]["halo_score"], 0.0)
        self.assertEqual(next(g for g in rep_clean["gates"] if g["id"] == 4)["status"], "PASS")

        halo = clean.copy()
        halo[:, 14:16] = 5
        halo[:, 16:18] = 250
        rep_halo = rvs.evaluate_scorecard(seq_paths=[_save_png(self.tmp / "halo.png", halo)])
        self.assertGreater(rep_halo["metrics"]["halo"]["halo_score"], 0.1)
        self.assertEqual(next(g for g in rep_halo["gates"] if g["id"] == 4)["status"], "FAIL")

    def test_gate5_starburst_energy_clean_vs_diffraction_tail(self) -> None:
        clean = np.full((48, 48, 3), 25, dtype=np.uint8)
        clean[24, 24] = 255
        rep_clean = rvs.evaluate_scorecard(seq_paths=[_save_png(self.tmp / "sb_clean.png", clean)])
        self.assertEqual(rep_clean["metrics"]["starburst"]["starburst_energy"], 0.0)
        self.assertEqual(next(g for g in rep_clean["gates"] if g["id"] == 5)["status"], "PASS")

        burst = clean.copy()
        burst[18:31, 24] = 160
        burst[24, 18:31] = 160
        burst[24, 24] = 255
        rep_burst = rvs.evaluate_scorecard(seq_paths=[_save_png(self.tmp / "sb_burst.png", burst)])
        self.assertGreater(rep_burst["metrics"]["starburst"]["starburst_energy"], 0.5)
        self.assertEqual(next(g for g in rep_burst["gates"] if g["id"] == 5)["status"], "FAIL")

    def test_gate5_starburst_hdr_superwhite_npy(self) -> None:
        hdr = np.full((32, 32, 3), 0.2, dtype=np.float32)
        hdr[16, 10:23] = 0.8
        hdr[10:23, 16] = 0.8
        hdr[16, 16] = 5.0
        p = self.tmp / "hdr.npy"
        np.save(p, hdr)
        rep = rvs.evaluate_scorecard(seq_paths=[p])
        self.assertGreater(rep["metrics"]["starburst"]["starburst_energy"], 0.5)
        self.assertGreater(rep["metrics"]["starburst"]["super_white_frac"], 0.0)

    def test_gate6_cobalt_shadow_and_sunlit_br(self) -> None:
        good = np.zeros((20, 20, 3), dtype=np.uint8)
        good[:10, :] = [40, 60, 100]  # cool cobalt shadow B/R = 2.5
        good[10:, :] = [235, 225, 210]  # warm sunlit snow B/R = 0.89
        rep_ok = rvs.evaluate_scorecard(seq_paths=[_save_png(self.tmp / "br_ok.png", good)])
        br = rep_ok["metrics"]["color_br"]
        self.assertGreater(br["cobalt_shadow_br"], 2.0)
        self.assertLess(br["sunlit_br"], 1.0)
        self.assertEqual(next(g for g in rep_ok["gates"] if g["id"] == 6)["status"], "PASS")

        bad = np.zeros((20, 20, 3), dtype=np.uint8)
        bad[:10, :] = [100, 60, 40]  # warm shadow B/R = 0.4
        bad[10:, :] = [180, 210, 240]  # blue sunlit snow B/R = 1.33
        rep_bad = rvs.evaluate_scorecard(seq_paths=[_save_png(self.tmp / "br_bad.png", bad)])
        self.assertEqual(next(g for g in rep_bad["gates"] if g["id"] == 6)["status"], "FAIL")

    def test_gate7_ui_drift_lsb_exact_lock_and_detection(self) -> None:
        a = np.full((24, 24, 3), 100, dtype=np.uint8)
        b = a.copy()
        b[10:20, 10:20] = 180  # world changed outside UI mask
        mask = np.zeros((24, 24), dtype=np.uint8)
        mask[0:6, 0:6] = 255
        pa = _save_png(self.tmp / "ui_a.png", a)
        pb = _save_png(self.tmp / "ui_b.png", b)
        pm = _save_png(self.tmp / "ui_mask.png", mask)

        rep_ok = rvs.evaluate_scorecard(before_paths=[pa], after_paths=[pb], ui_mask_path=pm)
        self.assertEqual(rep_ok["metrics"]["ui_drift"]["ui_drift_lsb"], 0.0)
        self.assertEqual(next(g for g in rep_ok["gates"] if g["id"] == 7)["status"], "PASS")

        b_drift = b.copy()
        b_drift[2, 3, 1] = 101  # 1 LSB drift inside UI mask
        pd = _save_png(self.tmp / "ui_drift.png", b_drift)
        rep_fail = rvs.evaluate_scorecard(before_paths=[pa], after_paths=[pd], ui_mask_path=pm)
        self.assertEqual(rep_fail["metrics"]["ui_drift"]["ui_drift_lsb"], 1.0)
        self.assertEqual(rep_fail["metrics"]["ui_drift"]["drift_pixels"], 1)
        self.assertEqual(next(g for g in rep_fail["gates"] if g["id"] == 7)["status"], "FAIL")

    def test_gate8_non_finite_injection_npy_and_pfm(self) -> None:
        arr = np.full((16, 16, 3), 0.5, dtype=np.float32)
        arr[2, 3, 0] = np.nan
        arr[4, 5, 1] = np.inf
        arr[6, 7, 2] = -np.inf
        p_npy = self.tmp / "bad.npy"
        np.save(p_npy, arr)
        rep_npy = rvs.evaluate_scorecard(seq_paths=[p_npy])
        self.assertEqual(rep_npy["metrics"]["non_finite"]["non_finite_count"], 3)
        self.assertEqual(next(g for g in rep_npy["gates"] if g["id"] == 8)["status"], "FAIL")

        p_pfm = _save_pfm(self.tmp / "bad.pfm", arr)
        rep_pfm = rvs.evaluate_scorecard(seq_paths=[p_pfm])
        self.assertEqual(rep_pfm["metrics"]["non_finite"]["non_finite_count"], 3)
        self.assertEqual(next(g for g in rep_pfm["gates"] if g["id"] == 8)["status"], "FAIL")

        clean_pfm = _save_pfm(self.tmp / "ok.pfm", np.full((8, 8, 3), 0.4, dtype=np.float32))
        rep_ok = rvs.evaluate_scorecard(seq_paths=[clean_pfm])
        self.assertEqual(rep_ok["metrics"]["non_finite"]["non_finite_count"], 0)
        self.assertEqual(next(g for g in rep_ok["gates"] if g["id"] == 8)["status"], "PASS")

    def test_gate9_gpu_timings_pass_and_fail(self) -> None:
        ok_json = self.tmp / "t_ok.json"
        ok_json.write_text(json.dumps({"gpu_ms": [8.0, 9.5, 10.0, 11.2, 12.0]}), encoding="utf-8")
        p = _save_png(self.tmp / "frame.png", np.full((12, 12, 3), 128, dtype=np.uint8))
        rep_ok = rvs.evaluate_scorecard(seq_paths=[p], timings_json=ok_json)
        gp = rep_ok["metrics"]["gpu_ms"]
        self.assertAlmostEqual(gp["p50_ms"], 10.0, places=3)
        self.assertAlmostEqual(gp["fps_p50"], 100.0, places=2)
        self.assertEqual(next(g for g in rep_ok["gates"] if g["id"] == 9)["status"], "PASS")

        bad_json = self.tmp / "t_bad.json"
        bad_json.write_text(json.dumps([12.0, 14.0, 18.5, 22.0]), encoding="utf-8")
        rep_fail = rvs.evaluate_scorecard(seq_paths=[p], timings_json=bad_json)
        self.assertGreater(rep_fail["metrics"]["gpu_ms"]["p99_ms"], 16.67)
        self.assertEqual(next(g for g in rep_fail["gates"] if g["id"] == 9)["status"], "FAIL")

    def test_edge_case_1x1_and_flat_frame(self) -> None:
        px = _save_png(self.tmp / "one.png", np.array([[[120, 120, 120]]], dtype=np.uint8))
        rep_1 = rvs.evaluate_scorecard(seq_paths=[px])
        self.assertEqual(rep_1["resolution"], [1, 1])
        self.assertEqual(rep_1["metrics"]["halo"]["halo_score"], 0.0)
        self.assertEqual(rep_1["metrics"]["starburst"]["starburst_energy"], 0.0)
        self.assertEqual(rep_1["metrics"]["non_finite"]["non_finite_count"], 0)

        flat = _save_png(self.tmp / "flat.png", np.full((32, 32, 3), 255, dtype=np.uint8))
        rep_flat = rvs.evaluate_scorecard(seq_paths=[flat])
        self.assertEqual(rep_flat["metrics"]["halo"]["halo_score"], 0.0)
        self.assertEqual(rep_flat["metrics"]["starburst"]["starburst_energy"], 0.0)
        self.assertAlmostEqual(rep_flat["metrics"]["color_br"]["cobalt_shadow_br"], 1.0, places=4)

    def test_edge_case_empty_seq_and_mismatched_dims(self) -> None:
        empty_dir = self.tmp / "empty"
        empty_dir.mkdir()
        res_empty = self._run_cli("--seq-dir", str(empty_dir))
        self.assertNotEqual(res_empty.returncode, 0)
        self.assertIn("No supported frames", res_empty.stderr)

        a = _save_png(self.tmp / "a.png", np.full((16, 16, 3), 100, dtype=np.uint8))
        b = _save_png(self.tmp / "b.png", np.full((24, 16, 3), 100, dtype=np.uint8))
        res_mis = self._run_cli("--before", str(a), "--after", str(b))
        self.assertNotEqual(res_mis.returncode, 0)
        self.assertIn("Mismatched", res_mis.stderr)

    def test_cli_json_md_and_enforce_gates(self) -> None:
        a = _save_png(self.tmp / "cli_a.png", np.full((20, 20, 3), 100, dtype=np.uint8))
        b = _save_png(self.tmp / "cli_b.png", np.full((20, 20, 3), 100, dtype=np.uint8))
        mask = _save_png(self.tmp / "cli_m.png", np.full((20, 20), 255, dtype=np.uint8))
        timings = self.tmp / "cli_t.json"
        timings.write_text(json.dumps({"gpu_ms": [10.0, 10.5, 11.0]}), encoding="utf-8")
        json_out = self.tmp / "out" / "scorecard.json"
        md_out = self.tmp / "out" / "scorecard.md"

        res_ok = self._run_cli(
            "--before", str(a),
            "--after", str(b),
            "--ui-mask", str(mask),
            "--timings-json", str(timings),
            "--json-out", str(json_out),
            "--md-out", str(md_out),
            "--enforce-gates",
        )
        self.assertEqual(res_ok.returncode, 0, msg=res_ok.stderr)
        data = json.loads(json_out.read_text(encoding="utf-8"))
        self.assertTrue(data["passed"])
        self.assertEqual(len(data["gates"]), 10)
        self.assertIn("Real-Video Scorecard", md_out.read_text(encoding="utf-8"))
        gate10 = next(g for g in data["gates"] if g["id"] == 10)
        self.assertEqual(gate10["status"], "SKIP")

        b_drift = np.full((20, 20, 3), 100, dtype=np.uint8)
        b_drift[5, 5, 0] = 105
        pd = _save_png(self.tmp / "cli_d.png", b_drift)
        res_fail = self._run_cli(
            "--before", str(a),
            "--after", str(pd),
            "--ui-mask", str(mask),
            "--enforce-gates",
        )
        self.assertEqual(res_fail.returncode, 1)

    def test_st2084_pq_oetf_reference_points(self) -> None:
        self.assertEqual(rvs.st2084_pq_oetf(0.0), 0.0)
        self.assertEqual(rvs.st2084_pq_oetf(-5.0), 0.0)
        self.assertEqual(rvs.st2084_pq_oetf(float("nan")), 0.0)
        self.assertAlmostEqual(rvs.st2084_pq_oetf(100.0), 0.50807842, places=5)
        self.assertAlmostEqual(rvs.st2084_pq_oetf(1000.0), 0.75182710, places=5)
        self.assertAlmostEqual(rvs.st2084_pq_oetf(10000.0), 1.0, places=6)
        self.assertAlmostEqual(rvs.st2084_pq_oetf(20000.0), 1.0, places=6)

    def test_gate10_hdr_pq_headroom_pfm_and_diffuse_white_scaling(self) -> None:
        # Linear HDR scene with diffuse snow ~0.85 and real super-white sun glint at 8.0x (800 nits @ 100-nit DW).
        hdr = np.full((32, 32, 3), 0.85, dtype=np.float32)
        hdr[16, 16] = [8.0, 7.6, 7.0]
        pfm_path = _save_pfm(self.tmp / "hdr_glint.pfm", hdr)

        rep_100 = rvs.evaluate_scorecard(seq_paths=[pfm_path], diffuse_white_nits=100.0)
        hh = rep_100["metrics"]["hdr_headroom"]
        self.assertEqual(hh["status"], "OK")
        self.assertTrue(hh["is_linear_hdr"])
        self.assertAlmostEqual(hh["peak_linear"], 8.0, places=4)
        self.assertAlmostEqual(hh["peak_nits"], 800.0, places=3)
        self.assertAlmostEqual(hh["pq_headroom_stops"], 3.0, places=4)
        self.assertGreater(hh["pq_headroom_above_diffuse"], 0.20)
        self.assertGreater(hh["super_white_frac"], 0.0)
        gate10 = next(g for g in rep_100["gates"] if g["id"] == 10)
        self.assertEqual(gate10["status"], "PASS")

        # Configurable --diffuse-white-nits=203 scales peak_nits cleanly (8.0 * 203 = 1624 nits)
        # and passes Gate 10 because peak_nits > diffuse_white_nits with positive PQ headroom.
        rep_203 = rvs.evaluate_scorecard(seq_paths=[pfm_path], diffuse_white_nits=203.0)
        self.assertAlmostEqual(rep_203["metrics"]["hdr_headroom"]["peak_nits"], 1624.0, places=2)
        self.assertAlmostEqual(rep_203["metrics"]["hdr_headroom"]["pq_headroom_stops"], 3.0, places=4)
        self.assertEqual(next(g for g in rep_203["gates"] if g["id"] == 10)["status"], "PASS")

        # Flat HDR frame with no super-white headroom fails Gate 10 both at 100 nits (85 nits < 150)
        # AND at 203 nits (172.55 nits > 150 absolute floor, but <= 203 diffuse white & 0 EV headroom).
        flat_hdr = np.full((24, 24, 3), 0.85, dtype=np.float32)
        flat_pfm = _save_pfm(self.tmp / "hdr_flat.pfm", flat_hdr)
        rep_low = rvs.evaluate_scorecard(seq_paths=[flat_pfm], diffuse_white_nits=100.0)
        self.assertEqual(next(g for g in rep_low["gates"] if g["id"] == 10)["status"], "FAIL")
        rep_flat_203 = rvs.evaluate_scorecard(seq_paths=[flat_pfm], diffuse_white_nits=203.0)
        self.assertAlmostEqual(rep_flat_203["metrics"]["hdr_headroom"]["peak_nits"], 172.55, places=2)
        self.assertEqual(rep_flat_203["metrics"]["hdr_headroom"]["pq_headroom_stops"], 0.0)
        self.assertEqual(next(g for g in rep_flat_203["gates"] if g["id"] == 10)["status"], "FAIL")

        # Runaway HDR blowout > 10,000 nits (150.0 * 100 = 15,000 nits) fails Gate 10.
        blow_hdr = np.full((24, 24, 3), 0.5, dtype=np.float32)
        blow_hdr[10, 10] = [150.0, 150.0, 150.0]
        blow_pfm = _save_pfm(self.tmp / "hdr_blow.pfm", blow_hdr)
        rep_hi = rvs.evaluate_scorecard(seq_paths=[blow_pfm], diffuse_white_nits=100.0)
        self.assertGreater(rep_hi["metrics"]["hdr_headroom"]["clipped_above_10000_nits_frac"], 0.0)
        self.assertEqual(next(g for g in rep_hi["gates"] if g["id"] == 10)["status"], "FAIL")

    def test_linear_hdr_starburst_vs_sdr_tonemapped_mode(self) -> None:
        # Linear HDR with super-white glint core and optical starburst diffraction tail.
        hdr = np.full((48, 48, 3), 0.35, dtype=np.float32)
        hdr[24, 24] = [12.0, 11.5, 10.8]
        for k in range(2, 7):
            hdr[24, 24 + k] = 0.70
            hdr[24, 24 - k] = 0.70
            hdr[24 + k, 24] = 0.70
            hdr[24 - k, 24] = 0.70
        pfm = _save_pfm(self.tmp / "hdr_sb.pfm", hdr)
        rep_hdr = rvs.evaluate_scorecard(seq_paths=[pfm], diffuse_white_nits=100.0)
        sb_hdr = rep_hdr["metrics"]["starburst"]
        self.assertEqual(sb_hdr["mode"], "linear_hdr")
        self.assertTrue(sb_hdr["hdr_linear_measured"])
        self.assertAlmostEqual(sb_hdr["linear_super_white_peak"], 12.0, places=3)
        self.assertGreater(sb_hdr["linear_tail_p95_nits"], 10.0)
        self.assertGreater(sb_hdr["starburst_energy"], 0.5)

        # SDR PNG marks sdr_tonemapped mode explicitly.
        sdr = _save_png(self.tmp / "sdr_sb.png", np.full((32, 32, 3), 120, dtype=np.uint8))
        rep_sdr = rvs.evaluate_scorecard(seq_paths=[sdr])
        self.assertEqual(rep_sdr["metrics"]["starburst"]["mode"], "sdr_tonemapped")
        self.assertFalse(rep_sdr["metrics"]["starburst"]["hdr_linear_measured"])

        # CLI rejects non-positive --diffuse-white-nits cleanly.
        res_bad = self._run_cli("--frames", str(pfm), "--diffuse-white-nits", "0")
        self.assertEqual(res_bad.returncode, 2)

    def test_psnr_ssim_identical_vs_degraded_and_hdr(self) -> None:
        base = np.zeros((32, 32, 3), dtype=np.uint8)
        base[:, :16] = [40, 70, 120]
        base[:, 16:] = [220, 210, 195]
        ref = _save_png(self.tmp / "iq_ref.png", base)
        same = _save_png(self.tmp / "iq_same.png", base)
        rep_same = rvs.evaluate_scorecard(seq_paths=[same], ref_path=ref)
        iq_same = rep_same["metrics"]["image_quality"]
        self.assertEqual(iq_same["status"], "OK")
        self.assertEqual(iq_same["mode"], "ref")
        self.assertTrue(np.isinf(iq_same["psnr_db"]))
        self.assertAlmostEqual(iq_same["ssim"], 1.0, places=5)

        noisy = base.astype(np.int16)
        noisy[::2, ::2] += 25
        noisy[1::2, 1::2] -= 25
        deg = _save_png(self.tmp / "iq_deg.png", np.clip(noisy, 0, 255).astype(np.uint8))
        rep_deg = rvs.evaluate_scorecard(seq_paths=[deg], ref_path=ref)
        iq_deg = rep_deg["metrics"]["image_quality"]
        self.assertLess(iq_deg["psnr_db"], 30.0)
        self.assertGreater(iq_deg["psnr_db"], 10.0)
        self.assertLess(iq_deg["ssim"], 0.99)
        self.assertGreater(iq_deg["ssim"], 0.2)

        hdr_ref = np.full((24, 24, 3), 0.6, dtype=np.float32)
        hdr_ref[12, 12] = [6.0, 5.5, 5.0]
        hdr_cur = hdr_ref.copy()
        hdr_cur[4:8, 4:8] = 0.65
        p_ref = _save_pfm(self.tmp / "iq_hdr_ref.pfm", hdr_ref)
        p_cur = _save_pfm(self.tmp / "iq_hdr_cur.pfm", hdr_cur)
        rep_hdr = rvs.evaluate_scorecard(seq_paths=[p_cur], ref_path=p_ref)
        iq_hdr = rep_hdr["metrics"]["image_quality"]
        self.assertEqual(iq_hdr["status"], "OK")
        self.assertTrue(np.isfinite(iq_hdr["psnr_db"]))
        self.assertGreater(iq_hdr["psnr_db"], 35.0)
        self.assertGreater(iq_hdr["ssim"], 0.95)

    def test_oracle_compare_pass_full_9_metrics_and_report_md(self) -> None:
        # Build a clean 2-frame linear HDR sequence with cobalt shadow, sunlit snow,
        # super-white sun glint (800 nits = +3.0 EV @ 100-nit diffuse white), and locked UI.
        frame = np.zeros((32, 32, 3), dtype=np.float32)
        frame[:16, :] = [0.15, 0.24, 0.42]  # cobalt shadow B/R = 2.8
        frame[16:, :] = [0.92, 0.88, 0.82]  # warm sunlit snow B/R = 0.89
        frame[24, 24] = [8.0, 7.6, 7.0]     # 800-nit glint
        frame[0:6, 0:6] = [0.25, 0.75, 0.875]  # locked UI region
        ref = _save_pfm(self.tmp / "or_ref.pfm", frame)
        f0 = _save_pfm(self.tmp / "or_f0.pfm", frame)
        f1 = _save_pfm(self.tmp / "or_f1.pfm", frame)
        mask_arr = np.zeros((32, 32), dtype=np.uint8)
        mask_arr[0:6, 0:6] = 255
        mask = _save_png(self.tmp / "or_mask.png", mask_arr)

        timings = self.tmp / "or_timings.json"
        timings.write_text(
            json.dumps({"gpu_ms": [6.8, 7.0, 7.2, 7.4], "vram_mib": 78.77}),
            encoding="utf-8",
        )
        oracle = self.tmp / "x17_ue58_oracle.json"
        oracle.write_text(
            json.dumps(
                {
                    "label": "x17 RTX 3070 / UE 5.8 Lumen+DLSS",
                    "hardware": "RTX 3070 Laptop 8GB",
                    "gpu_ms_p50": 14.2,
                    "gpu_ms_p99": 18.9,
                    "vram_mib": 1420.0,
                    "psnr_db": 34.5,
                    "ssim": 0.945,
                    "halo_score": 0.035,
                    "flicker_rms": 0.018,
                    "ui_drift_lsb": 0.0,
                    "hdr_pq_headroom_stops": 2.4,
                }
            ),
            encoding="utf-8",
        )
        json_out = self.tmp / "out" / "oracle_report.json"
        report_md = self.tmp / "out" / "oracle_bench.md"

        res = self._run_cli(
            "--frames", str(f0), str(f1),
            "--ref", str(ref),
            "--ui-mask", str(mask),
            "--timings-json", str(timings),
            "--compare-oracle", str(oracle),
            "--json-out", str(json_out),
            "--report-md", str(report_md),
            "--enforce-gates",
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr + "\n" + res.stdout)
        data = json.loads(json_out.read_text(encoding="utf-8"))
        self.assertTrue(data["passed"])
        oc = data["oracle_comparison"]
        self.assertEqual(oc["verdict"], "PASS")
        self.assertTrue(oc["passed"])
        self.assertEqual(oc["compared_metrics"], 9)
        self.assertEqual(oc["passed_metrics"], 9)
        self.assertEqual(oc["failed_metrics"], [])

        rows = {r["metric"]: r for r in oc["rows"]}
        self.assertAlmostEqual(rows["frame_time_p50_ms"]["ratio"], 14.2 / 7.1, places=2)
        self.assertAlmostEqual(rows["vram_mib"]["ratio"], 1420.0 / 78.77, places=2)
        self.assertEqual(rows["ui_drift_lsb"]["status"], "PASS")
        self.assertEqual(rows["hdr_pq_headroom_stops"]["status"], "PASS")

        md = report_md.read_text(encoding="utf-8")
        self.assertIn("## Oracle Comparison: Foreplay vs x17 RTX 3070 / UE 5.8 Lumen+DLSS", md)
        self.assertIn("| Metric | Goal | Foreplay | Oracle | Delta / Speedup | Verdict |", md)
        self.assertIn("Gate 10 HDR PQ Headroom (EV)", md)
        self.assertIn("faster", md)
        self.assertIn("less", md)
        self.assertIn("**Oracle Verdict:** PASS (9/9 metrics)", md)

    def test_oracle_compare_fail_and_tolerances(self) -> None:
        fp_json = self.tmp / "fp_slow.json"
        fp_json.write_text(
            json.dumps(
                {
                    "gpu_ms_p50": 15.0,
                    "gpu_ms_p99": 21.0,
                    "vram_mib": 600.0,
                    "psnr_db": 31.0,
                    "ssim": 0.910,
                    "halo_score": 0.050,
                    "flicker_rms": 0.025,
                    "ui_drift_lsb": 1.0,
                    "hdr_pq_headroom_stops": 1.8,
                }
            ),
            encoding="utf-8",
        )
        oracle = self.tmp / "oracle_strict.json"
        oracle.write_text(
            json.dumps(
                {
                    "label": "UE 5.8 Reference",
                    "gpu_ms_p50": 14.0,
                    "gpu_ms_p99": 18.0,
                    "vram_mib": 500.0,
                    "psnr_db": 34.0,
                    "ssim": 0.940,
                    "halo_score": 0.030,
                    "flicker_rms": 0.015,
                    "ui_drift_lsb": 0.0,
                    "hdr_pq_headroom_stops": 2.4,
                }
            ),
            encoding="utf-8",
        )
        md_fail = self.tmp / "fail.md"
        res_fail = self._run_cli(
            "--foreplay-json", str(fp_json),
            "--compare-oracle", str(oracle),
            "--report-md", str(md_fail),
            "--enforce-gates",
        )
        self.assertEqual(res_fail.returncode, 1)
        md_text = md_fail.read_text(encoding="utf-8")
        self.assertIn("**Oracle Verdict:** FAIL", md_text)
        self.assertIn("frame_time_p50_ms", md_text)
        self.assertIn("ui_drift_lsb", md_text)

        # With explicit tolerances covering the small p50 margin, p50 passes deterministically.
        oracle_tol = self.tmp / "oracle_tol.json"
        oracle_tol.write_text(
            json.dumps(
                {
                    "label": "UE 5.8 Tolerance",
                    "gpu_ms_p50": 14.0,
                    "tolerances": {"frame_time_p50_ms": 1.5},
                }
            ),
            encoding="utf-8",
        )
        res_tol = self._run_cli(
            "--foreplay-json", str(fp_json),
            "--compare-oracle", str(oracle_tol),
            "--enforce-gates",
        )
        self.assertEqual(res_tol.returncode, 0, msg=res_tol.stderr + "\n" + res_tol.stdout)

    def test_oracle_compare_inconclusive_and_input_validation(self) -> None:
        fp_json = self.tmp / "fp_min.json"
        fp_json.write_text(json.dumps({"gpu_ms_p50": 8.0}), encoding="utf-8")
        empty_oracle = self.tmp / "oracle_empty.json"
        empty_oracle.write_text(json.dumps({"label": "Empty Oracle"}), encoding="utf-8")
        json_out = self.tmp / "inconc.json"

        res_inc = self._run_cli(
            "--foreplay-json", str(fp_json),
            "--compare-oracle", str(empty_oracle),
            "--json-out", str(json_out),
            "--enforce-gates",
        )
        self.assertEqual(res_inc.returncode, 1)
        data = json.loads(json_out.read_text(encoding="utf-8"))
        self.assertEqual(data["oracle_comparison"]["verdict"], "INCONCLUSIVE")
        self.assertFalse(data["oracle_comparison"]["passed"])

        # Negative --vram-mib and non-finite oracle values are rejected with exit code 2.
        res_neg_vram = self._run_cli(
            "--foreplay-json", str(fp_json),
            "--compare-oracle", str(empty_oracle),
            "--vram-mib", "-5",
        )
        self.assertEqual(res_neg_vram.returncode, 2)

        bad_oracle = self.tmp / "oracle_nan.json"
        bad_oracle.write_text('{"label": "Bad", "gpu_ms_p50": NaN}', encoding="utf-8")
        res_nan = self._run_cli(
            "--foreplay-json", str(fp_json),
            "--compare-oracle", str(bad_oracle),
        )
        self.assertEqual(res_nan.returncode, 2)


if __name__ == "__main__":
    unittest.main()
