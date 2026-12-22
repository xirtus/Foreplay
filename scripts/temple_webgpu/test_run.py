"""Input checks run without a GPU. The capture itself always requires WebGPU."""
import base64
import json
from pathlib import Path
import struct
import tempfile
import unittest

from run import PROBE_NAMES, check_plan, export_player, inputs


class ExportContract(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.manifest = dict(width=17, height=16, workgroups=[3, 2, 1], frameCount=2, scratchBytes=17 * 16 * 48)
        (self.directory / "banks.bin").write_bytes(bytes(32768))
        (self.directory / "frames.bin").write_bytes(struct.pack("<II6f", 17, 16, 0, 0, 0, 0, 0, 0) * 2)
        for shader in ("full", "geometry", "shade"):
            (self.directory / (shader + ".wgsl")).touch()

    def load(self):
        (self.directory / "manifest.json").write_text(json.dumps(self.manifest))
        return inputs(self.directory)

    def test_odd_viewport_and_multiframe_lengths(self):
        _, sizes = self.load()
        self.assertEqual(sizes["webgpu16.rgba"], 17 * 16 * 4 * 2)
        self.assertEqual(sizes["webgpu32.f32"], 256 * 4 * 2)
        self.manifest["workgroups"] = [2, 2, 1]
        with self.assertRaisesRegex(ValueError, "dispatch"):
            self.load()

    def test_tile_dispatch_requires_the_new_grid_and_keeps_pixel_buffer_sizes(self):
        self.manifest["tileSize"] = 16
        with self.assertRaisesRegex(ValueError, "dispatch"):
            self.load()
        self.manifest["workgroups"] = [2, 1, 1]
        _, sizes = self.load()
        self.assertEqual(sizes["webgpu32.rgba"], 17 * 16 * 4 * 2)
        self.assertEqual(sizes["webgpu16.f32"], 256 * 4 * 2)
        self.manifest["tileSize"] = 15
        with self.assertRaisesRegex(ValueError, "tileSize"):
            self.load()

    def test_inconsistent_frame_and_nonfinite_time(self):
        frames = self.directory / "frames.bin"
        for width, time in ((18, 0), (17, float("nan"))):
            frames.write_bytes(frames.read_bytes()[:32] + struct.pack("<II6f", width, 16, time, 0, 0, 0, 0, 0))
            with self.assertRaisesRegex(ValueError, "frame 1"):
                self.load()

    def test_standalone_html_embeds_binary_assets_without_evaluating_text(self):
        assets, _ = self.load()
        assets["walk.bin"] = b"collision boxes"
        assets["walk.expected"] = b"expected trace"
        assets["probe.bin"] = b"verification only"
        assets["full.wgsl"] = b"// </script><script>alert(1)</script>"
        target = self.directory / "island.html"
        export_player(assets, target)
        html = target.read_text()
        self.assertNotIn("alert(1)", html)
        self.assertNotIn("probe.bin", html)
        self.assertIn(base64.b64encode(assets["walk.bin"]).decode("ascii"), html)
        self.assertNotIn(base64.b64encode(assets["walk.expected"]).decode("ascii"), html)
        self.assertNotIn(base64.b64encode(assets["probe.bin"]).decode("ascii"), html)
        self.assertIn(base64.b64encode(assets["full.wgsl"]).decode("ascii"), html)
        self.assertNotIn('from "./temple.js"', html)

    def test_probe_plan_rejects_unchanged_input_or_missing_reference_proof(self):
        plan = [{"name": name, "offset": 0, "size": 4} for name in PROBE_NAMES]
        red = {"name": "referenceSkyRed", "offset": 4, "size": 4}
        assets = {"banks.bin": bytes(4), "reference.bin": bytes(8),
                  "probe.bin": b"abcd", "probe-reference.bin": b"abcdwxyz",
                  "probes.json": json.dumps({"packed": plan, "reference": plan+[red]})}
        check_plan(assets)
        assets["probe-reference.bin"] = b"abcd" + bytes(4)
        with self.assertRaisesRegex(ValueError, "unchanged reference probe referenceSkyRed"):
            check_plan(assets)
        assets["probes.json"] = json.dumps({"packed": plan, "reference": plan})
        with self.assertRaisesRegex(ValueError, "Incomplete reference"):
            check_plan(assets)

    def test_player_ignores_verification_inputs(self):
        (self.directory / "probe.bin").write_bytes(bytes(32768))
        with self.assertRaisesRegex(ValueError, "probe bank layout"):
            self.load()
        self.manifest["bankBytes"] = [4096, 6144, 4096, 8192, 8192, 2048]
        with self.assertRaisesRegex(ValueError, "Missing probes"):
            self.load()
        (self.directory / "reference.bin").write_bytes(b"unused")
        assets, _ = inputs(self.directory, verification=False)
        self.assertNotIn("probe.bin", assets)
        self.assertNotIn("reference.bin", assets)

    def test_walk_readback_contract_omitted_from_player(self):
        (self.directory / "walk.bin").write_bytes(bytes(8192))
        (self.directory / "walk.wgsl").touch()
        (self.directory / "walk.expected").write_bytes(bytes(31999))
        with self.assertRaisesRegex(ValueError, "walk input"):
            self.load()
        (self.directory / "walk.expected").write_bytes(bytes(32000))
        self.assertEqual(self.load()[1]["webgpu.walk"], 32000)
        assets, sizes = inputs(self.directory, verification=False)
        self.assertIn("walk.bin", assets)
        self.assertNotIn("walk.expected", assets)
        self.assertNotIn("walk.wgsl", assets)
        self.assertNotIn("webgpu.walk", sizes)

    def test_reference_requires_same_banks(self):
        (self.directory / "reference.wgsl").touch()
        (self.directory / "reference.bin").write_bytes(b"wrong scene")
        with self.assertRaisesRegex(ValueError, "banks differ"):
            self.load()


if __name__ == "__main__":
    unittest.main()
