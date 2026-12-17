# SPDX-License-Identifier: GPL-3.0-only
"""Negative controls for the mixed schedule and backend gates."""
import json
import unittest
from hashlib import sha256
from pathlib import Path
from itertools import combinations

from temple_schedule import check_pairs, delta


class ScheduleChecks(unittest.TestCase):
    def test_two_lsb_is_not_transitive(self):
        a, b, c = (bytes((v, 0, 0, 255)) for v in (0, 2, 4))
        self.assertEqual(delta(a, b, 1)["maxChannelLsb"], 2)
        self.assertEqual(delta(b, c, 1)["maxChannelLsb"], 2)
        with self.assertRaisesRegex(ValueError, "4 LSB"):
            delta(a, c, 1)

    def test_invalid_alpha_or_short_readback(self):
        for data in (b"", bytes(4)):
            with self.assertRaises(ValueError):
                delta(data, data, 1)

    def test_old_pairs_and_duplicates_do_not_cover_switches(self):
        names = ["metal16", "vulkan16", "webgpu16", "metal32", "vulkan32", "webgpu32"]
        refs = ["metalRef", "vulkanRef", "webgpuRef"]
        good = dict(passed=True, maxChannelLsb=1, channelsOver2=0)
        pairs = {a+"-"+b: good for group in [names, refs] for a, b in combinations(group, 2)}
        report = dict(comparisons=pairs, fidelity={key: good for key in names})
        check_pairs(report)
        del pairs["metal16-webgpu32"]
        with self.assertRaisesRegex(ValueError, "mixed-profile"):
            check_pairs(report)
        pairs["webgpu32-metal32"] = good
        with self.assertRaisesRegex(ValueError, "mixed-profile"):
            check_pairs(report)

    def test_published_sweeps_reconcile(self):
        directory = Path(__file__).resolve().parents[1] / "docs/ports/temple-gpu"
        paired = json.loads((directory / "schedule-640x360.json").read_bytes())
        self.assertEqual(paired["reports"], [
            sha256((directory / name).read_bytes()).hexdigest()
            for name in ("64-lane-640x360.json", "verified-640x360.json")
        ])
        for size in ("256x144", "257x145", "640x360", "1280x720", "1920x1080"):
            report = json.loads((directory / f"verified-{size}.json").read_bytes())
            self.assertEqual(f"{report['width']}x{report['height']}", size)
            self.assertTrue(report["passed"] and report["walk"]["cpu"]["passed"])
            self.assertEqual(report["workgroupInvocations"], 256)
            self.assertEqual(report["frames"], 40)
            self.assertEqual(sum(report["bankBytes"]), 32768)
            check_pairs(report)
            for backend in ("metal", "vulkan", "webgpu"):
                hw = report["hardware"][backend]
                self.assertEqual(hw["inputs"], report["hardware"]["metal"]["inputs"])
                self.assertEqual(hw["verifiedWalkTicks"], 1000)
                if backend == "webgpu":
                    self.assertIs(hw["adapter"]["isFallbackAdapter"], False)
                for profile in ("32", "16", "Ref"):
                    row = hw["measurements"][profile]
                    self.assertEqual(len(row["bankProbes"]), 19 if profile == "Ref" else 18)
                    self.assertIs(row["repeatIdentical"], True)
                    if profile != "Ref":
                        quality = report["fidelity"][backend + profile]
                        self.assertGreaterEqual(quality["lowestSsim"], 0.97)
                        self.assertLessEqual(quality["highestMeanFlip"], 0.05)
                        self.assertEqual(quality["temporal"]["spikes"], 0)
                        ref = hw["measurements"]["Ref"]
                        timing = quality["efficiency"]["timing"]
                        expected = (ref["sceneBytes"] / (row["sceneBytes"] + row["transientBytes"])
                                    * ref[timing] / row[timing])
                        self.assertAlmostEqual(quality["efficiency"]["cei"], expected)
                        self.assertEqual(quality["efficiency"]["passesVisualEfficiency"], expected >= 100)
