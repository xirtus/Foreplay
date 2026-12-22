import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts import persona_tissue_reference as reference


class TissueReferenceTest(unittest.TestCase):
    def setUp(self):
        self.data = reference.fixture()
        self.digest = "a" * 64
        self.capture = reference.analytic_capture(self.data, self.digest)

    def test_closed_fixture_and_analytic_control(self):
        rest = self.data["rest_points_m"]
        volumes = [reference.signed_volume(rest, tet) for tet in self.data["tetrahedra"]]
        self.assertEqual(len(volumes), 12)
        self.assertGreater(min(volumes), 0)
        self.assertAlmostEqual(sum(volumes), 0.12 * 0.18**2, places=12)
        self.assertEqual(len(self.capture["samples"]), 481)
        self.assertEqual(self.capture["samples"][0]["points_m"], rest)
        matched = reference.compare(self.data, self.capture, self.capture)
        self.assertTrue(all(matched["fixture_checks"].values()))
        self.assertEqual(matched["point_error_max_mm"], 0)
        self.assertAlmostEqual(matched["capture"]["peak_lateral_bulge_mm"], 20.88457, places=4)
        self.assertAlmostEqual(matched["capture"]["peak_vertical_mm"], 1.68851, places=4)
        self.assertLess(matched["capture"]["volume_drift_p95_percent"], 1e-10)
        self.assertLess(matched["capture"]["final_max_residual_mm"], 1e-6)

    def test_validation_rejects_mismatched_fixture_and_broken_samples(self):
        for field, wrong in (("fixture_sha256", "b" * 64), ("sample_hz", 60), ("space", "world_mm")):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "mismatch"):
                reference.validate_capture(dict(self.capture, **{field: wrong}), self.digest, self.data)
        for field, wrong, message in (
            ("tick", 4, "out of sequence"),
            ("points_m", [], "missing fixture points"),
            ("points_m", [[float("nan"), 0, 0]] * 9, "invalid position"),
            ("points_m", [[10**400, 0, 0]] * 9, "invalid position"),
        ):
            value = copy.deepcopy(self.capture)
            value["samples"][2][field] = wrong
            with self.subTest(value=message), self.assertRaisesRegex(ValueError, message):
                reference.validate_capture(value, self.digest, self.data)

    def test_houdini_versions_and_settings_are_required(self):
        value = dict(self.capture, method="otis-sliding")
        with self.assertRaisesRegex(ValueError, "identify build"):
            reference.validate_capture(value, self.digest, self.data)
        value["provenance"] = {
            "version": "21.0.300", "license": "Test", "hip_sha256": "c" * 64,
            "solver_type": "otissolver", "output_node": "/obj/tests/output",
            "settings": {"backend": "test", "layer_mode": "sliding"},
        }
        with self.assertRaisesRegex(ValueError, "Houdini 22"):
            reference.validate_capture(value, self.digest, self.data)
        value["provenance"]["version"] = 22
        with self.assertRaisesRegex(ValueError, "identify build"):
            reference.validate_capture(value, self.digest, self.data)

    def test_metrics_detect_inversion_contact_and_pin_error(self):
        value = copy.deepcopy(self.capture)
        for tick in range(300, 360):
            points = value["samples"][tick]["points_m"]
            points[0][1] += 0.004
            points[4][0] += 0.006
            points[5], points[7] = points[7], points[5]
        matched = reference.compare(self.data, value, self.capture)
        self.assertFalse(matched["fixture_checks"]["no_inversion"])
        self.assertFalse(matched["fixture_checks"]["pin_error_max_under_0_5_mm"])
        self.assertFalse(matched["fixture_checks"]["penetration_p99_under_2_mm"])
        self.assertGreater(matched["point_error_max_mm"], 6.0)

    def test_contact_gate_detects_cage_that_withdraws_from_the_plate(self):
        value = copy.deepcopy(self.capture)
        for sample in value["samples"][300:361]:
            for index in reference.FREE_FACE:
                sample["points_m"][index][0] -= 0.003
        matched = reference.compare(self.data, value, self.capture)
        self.assertTrue(matched["fixture_checks"]["penetration_p99_under_2_mm"])
        self.assertFalse(matched["fixture_checks"]["contact_remains_engaged_at_dwell"])
        self.assertAlmostEqual(matched["capture"]["dwell_plane_clearance_max_mm"], 3)
        self.assertGreater(matched["free_face_contact_error_p95_mm"], 2.9)
        self.assertEqual(matched["free_face_pulse_error_p95_mm"], 0)

    def test_contact_does_not_distort_anchor_pulse_timing(self):
        value = copy.deepcopy(self.capture)
        for index in reference.FREE_FACE:
            value["samples"][330]["points_m"][index][1] += 0.030
        matched = reference.compare(self.data, value, self.capture)
        self.assertEqual(matched["capture"]["peak_vertical_tick"], 330)
        self.assertEqual(matched["capture"]["pulse_peak_vertical_tick"], 135)
        self.assertEqual(matched["pulse_peak_vertical_time_delta_ms"], 0)
        self.assertEqual(matched["capture"]["vertical_settling_after_anchor_stop_ms"], 175)

    def test_cli_round_trip_and_overwrite_rejection(self):
        script = Path(reference.__file__)

        def run(*args):
            return subprocess.run([sys.executable, "-B", script, *args], capture_output=True, text=True)

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            fixture, capture, metrics = (base / name for name in ("fixture.json", "analytic.json", "metrics.json"))
            for args in (
                ("fixture", fixture), ("analytic", fixture, capture),
                ("compare", fixture, capture, metrics, "--reference", capture, "--require-fixture-gates"),
            ):
                result = run(*args)
                self.assertEqual(result.returncode, 0, result.stderr)
            receipt = json.loads(metrics.read_bytes())
            self.assertEqual(receipt["point_error_p95_mm"], 0)
            self.assertTrue(all(receipt["fixture_checks"].values()))
            invalid_capture, invalid_metrics = base / "penetrating.json", base / "penetrating-metrics.json"
            penetrated = json.loads(capture.read_bytes())
            for frame in penetrated["samples"][300:361]:
                frame["points_m"][4][0] += 0.01
            invalid_capture.write_text(json.dumps(penetrated), encoding="utf-8")
            result = run("compare", fixture, invalid_capture, invalid_metrics, "--require-fixture-gates")
            self.assertEqual(result.returncode, 2)
            self.assertIn("penetration_p99_under_2_mm", result.stderr)
            self.assertFalse(json.loads(invalid_metrics.read_bytes())["fixture_checks"]["penetration_p99_under_2_mm"])
            self.assertEqual(run("fixture", fixture).returncode, 2)
            wrong_fixture = json.loads(fixture.read_bytes())
            wrong_fixture["driver"][12]["anchor_y_m"] = 0.1
            fixture.write_text(json.dumps(wrong_fixture), encoding="utf-8")
            failed_output = base / "invalid.json"
            result = run("compare", fixture, capture, failed_output)
            self.assertIn("does not match", result.stderr)
            self.assertFalse(failed_output.exists())


if __name__ == "__main__":
    unittest.main()
