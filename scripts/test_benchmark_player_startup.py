# SPDX-License-Identifier: GPL-3.0-only
import json
from pathlib import Path
import tempfile
import unittest
from argparse import Namespace
from unittest.mock import patch

try:
    from .benchmark_player_startup import compare, verify_run, verify_reuse, START, GRAPHICS, PRESENT
except ImportError:
    from benchmark_player_startup import compare, verify_run, verify_reuse, START, GRAPHICS, PRESENT


class StartupChecks(unittest.TestCase):
    def setUp(self):
        self.launch = {"width": 1600, "height": 900, "render_scale": 1.0,
                       "level": "trail-island", "spawn": "trail", "graphics": {"floor": "full"}}
        self.gpu = {"schema": "foreplay.player.adapter/1", "deviceType": "IntegratedGpu",
                    "backend": "Metal", "adapter": "Test"}
        self.scene = {"schema": START, "level": "trail-island", "spawn": "trail",
                      "genny": True, "clothed": True, "trails": 10}
        self.graphics = {"schema": GRAPHICS, "graphics": {"floor": "full"},
                         "grass": True, "neptune_falls": True, "tessera": True}
        self.present = {"schema": PRESENT, "width": 1600, "height": 900, "scale": 1.0,
                        "triangles": [1000, 400, 50], "kind": "present"}

    def window(self):
        log = "[scene] opaque 123 tris, glass 4 tris, roads 5 tris, 12 instanced sets (10000 tris)\n"
        log += "\n".join(map(json.dumps, [self.gpu, self.scene, self.graphics, self.present]))
        return verify_run(log, None, self.launch, None, {"present": 9, "exit": 10})

    def test_native_receipts_require_real_frames_on_hardware(self):
        self.assertEqual(self.window()["mesh"], [123, 4, 5, 12, 10000])
        for fields, key, invalid in ((self.gpu, "deviceType", "Cpu"),
                                     (self.scene, "clothed", False),
                                     (self.graphics, "tessera", False),
                                     (self.present, "scale", 0.5),
                                     (self.present, "triangles", [0, 0, 0])):
            with self.subTest(key=key):
                old = fields[key]
                fields[key] = invalid
                with self.assertRaises(ValueError):
                    self.window()
                fields[key] = old

    def test_cannot_compare_reduced_content_or_different_renderer(self):
        baseline = self.window()
        self.graphics["shared_geometry"] = True
        candidate = self.window()
        compare(baseline, candidate)
        for key, changed in (("mesh", [111, 4, 5, 12, 10000]), ("ray_tracing", True)):
            with self.assertRaises(ValueError):
                compare(baseline, dict(candidate, **{key: changed}))

    def test_reject_missing_or_reduced_reflection_geometry(self):
        self.graphics["ray_traced_water"] = True
        with self.assertRaisesRegex(ValueError, "missing reflection geometry"):
            self.window()
        del self.graphics["ray_traced_water"]
        baseline = dict(self.window(), ray_tracing=True, reflection_triangles=17007776)
        with self.assertRaisesRegex(ValueError, "unmatched reflection geometry"):
            compare(baseline, dict(baseline, reflection_triangles=14044123))

    def test_paired_trials_alternate_and_keep_separate_game_caches(self):
        if __package__:
            from . import benchmark_player_startup as bench
        else:
            import benchmark_player_startup as bench
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            (root / "play-scripts").mkdir()
            (root / "play-scripts/smoke.json").write_text("[]")
            (root / "Game.fpproject").write_text(json.dumps({"launch": self.launch}))
            for name in ("a", "b"):
                (root / name).write_bytes(b"FP_STARTUP_PROBE" + name.encode())
            calls = []

            def fake_launch(cmd, env, log):
                build, cache = cmd[0].name, Path(env["FP_CACHE_DIR"])
                self.assertFalse(set(env) & bench.OVERRIDES)
                self.assertNotIn("FP_NEAR", env)
                self.assertEqual(Path(env["FP_SETTINGS"]).parent, cache.parent)
                calls.append((build, cache))
                (cache / "derived").write_bytes(b"cooked")
                text = "[scene] opaque 123 tris, glass 4 tris, roads 5 tris, 12 instanced sets (10000 tris)\n"
                text += "\n".join(map(json.dumps, [self.gpu, self.scene, self.graphics, self.present]))
                return {"present": 8 if build == "a" else 4, "exit": 10}, text

            args = Namespace(output=root / "pair", reference_player=root / "a", player=root / "b",
                             project=root, warm=2, window=True, baseline=None)
            overrides = {key: "1" for key in (*bench.OVERRIDES, "FP_NEAR", "FP_SETTINGS")}
            for first, order in [(False, "abbaab"), (True, "baabba")]:
                calls.clear()
                args.output = root / order
                args.candidate_first = first
                with patch.dict(bench.os.environ, overrides), patch.object(bench, "timed_run", fake_launch):
                    bench.benchmark(args)
                self.assertEqual("".join(k for k, _ in calls), order)
                self.assertEqual(len(set(calls)), 2)
                self.assertNotEqual(calls[0][1], calls[1][1])
                report = json.loads((args.output / "candidate/receipt.json").read_text())
                self.assertTrue(report["passed"])
                self.assertEqual(report["speedup"], {"cold": 2, "warm_median": 2})
                self.assertEqual(report["cold_order"][0], "candidate" if first else "reference")

    def test_reuse_requires_the_same_static_products_and_fitting(self):
        def part(name, action, size=11):
            return dict(schema="foreplay.island.cache/1", part=name, action=action, bytes=size)
        cold = {"startup": [part("ground", "stored"), part("island-animal-0", "stored"),
                            {"outfit_cache": "cooked"}]}
        warm = {"startup": [part("ground", "hit"), {"outfit_cache": "hit"}]}
        self.assertEqual(verify_reuse(cold, warm)["hit_bytes"], 11)
        for records in ([], [part("ground", "hit")], [part("ground", "hit", 12), {"outfit_cache": "hit"}],
                        [*warm["startup"], part("ground", "stored")],
                        [*warm["startup"], part("island-animal-0", "stored")]):
            with self.assertRaises(ValueError):
                verify_reuse(cold, {"startup": records})
        self.assertEqual(verify_reuse({"startup": []}, {"startup": []})["stored_cold"], 0)

    def test_reject_repeated_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            names = ["opening", "run"]
            rows = [self.gpu, self.scene, self.graphics]
            for n, name in enumerate(names):
                data = b"\x89PNG\r\n\x1a\n" + bytes(8) + (1600).to_bytes(4, "big") + (900).to_bytes(4, "big")
                (dest / (name + ".png")).write_bytes(data)
                rows.append({"schema": "foreplay.player.shot/1", "name": name, "t": n,
                             "graphics": self.graphics["graphics"], "triangles": [1000, 400, 50]})
            log = "[scene] opaque 123 tris, glass 4 tris, roads 5 tris, 12 instanced sets (10000 tris)\n"
            log += "\n".join(map(json.dumps, rows))
            with self.assertRaisesRegex(ValueError, "no movement"):
                verify_run(log, dest, self.launch, names, {"first_capture": 9, "exit": 10})


if __name__ == "__main__":
    unittest.main()
