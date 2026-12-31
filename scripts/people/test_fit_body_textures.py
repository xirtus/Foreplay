#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Unit tests for glTF/GLB surface asset extraction in fit_body.py."""

import base64
import json
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import fit_body  # noqa: E402


def _make_png_rgba(width, height, pixel_fn):
    def chunk(tag, data):
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw = bytearray()
    for y in range(height):
        raw.append(0)
        for x in range(width):
            raw.extend(pixel_fn(x, y))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw)))
        + chunk(b"IEND", b"")
    )


def _pad4(data):
    rem = len(data) % 4
    return data if rem == 0 else data + (b"\x00" * (4 - rem))


def _build_synthetic_glb(albedo_png, normal_png, mr_png):
    positions = [
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0),
        (0.0, 1.0, 0.0),
    ]
    normals = [
        (0.0, 0.0, 1.0),
        (0.0, 0.0, 1.0),
        (0.0, 0.0, 1.0),
        (0.0, 0.0, 1.0),
    ]
    uvs = [
        (0.0, 0.0),
        (1.0, 0.0),
        (1.0, 1.0),
        (0.0, 1.0),
    ]
    indices = [0, 1, 2, 0, 2, 3]

    blob = bytearray()
    views = []

    def add_view(chunk_bytes):
        offset = len(blob)
        blob.extend(_pad4(chunk_bytes))
        idx = len(views)
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(chunk_bytes)})
        return idx

    bv_pos = add_view(struct.pack("<12f", *[c for p in positions for c in p]))
    bv_nrm = add_view(struct.pack("<12f", *[c for n in normals for c in n]))
    bv_uv = add_view(struct.pack("<8f", *[c for uv in uvs for c in uv]))
    bv_idx = add_view(struct.pack("<6H", *indices))
    bv_alb = add_view(albedo_png)
    bv_nrm_tex = add_view(normal_png)
    bv_mr_tex = add_view(mr_png)

    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 2.0, 1.0]}],
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": views,
        "accessors": [
            {"bufferView": bv_pos, "componentType": 5126, "count": 4, "type": "VEC3"},
            {"bufferView": bv_nrm, "componentType": 5126, "count": 4, "type": "VEC3"},
            {"bufferView": bv_uv, "componentType": 5126, "count": 4, "type": "VEC2"},
            {"bufferView": bv_idx, "componentType": 5123, "count": 6, "type": "SCALAR"},
        ],
        "images": [
            {"bufferView": bv_alb, "mimeType": "image/png"},
            {"bufferView": bv_nrm_tex, "mimeType": "image/png"},
            {"bufferView": bv_mr_tex, "mimeType": "image/png"},
        ],
        "textures": [
            {"source": 0},
            {"source": 1},
            {"source": 2},
        ],
        "materials": [
            {
                "name": "Skin",
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "metallicRoughnessTexture": {"index": 2},
                },
                "normalTexture": {"index": 1},
            }
        ],
        "meshes": [
            {
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                        "indices": 3,
                        "material": 0,
                    }
                ]
            }
        ],
    }

    json_bytes = json.dumps(doc).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "
    bin_bytes = bytes(blob)
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    return (
        struct.pack("<III", 0x46546C67, 2, total_len)
        + struct.pack("<II", len(json_bytes), 0x4E4F534A)
        + json_bytes
        + struct.pack("<II", len(bin_bytes), 0x004E4942)
        + bin_bytes
    )


class FitBodyTexturesTest(unittest.TestCase):
    def test_extract_glb_surface_assets_and_read_gltf_compat(self):
        albedo_png = _make_png_rgba(4, 4, lambda x, y: (x * 60, y * 60, 180, 255))
        normal_png = _make_png_rgba(4, 4, lambda _x, _y: (128, 128, 255, 255))
        mr_png = _make_png_rgba(4, 4, lambda _x, _y: (0, 140, 0, 255))
        glb = _build_synthetic_glb(albedo_png, normal_png, mr_png)

        with tempfile.TemporaryDirectory(prefix="fp-glb-test-") as tmp:
            glb_path = Path(tmp) / "head.glb"
            glb_path.write_bytes(glb)

            pos, tris = fit_body.read_gltf(glb_path)
            self.assertEqual(len(pos), 4)
            self.assertEqual(len(tris), 2)
            self.assertAlmostEqual(pos[2][1], 2.0)

            out_dir = Path(tmp) / "extracted"
            assets = fit_body.extract_gltf_surface_assets(glb_path, out_dir)
            self.assertTrue(assets["has_normals"])
            self.assertTrue(assets["has_uvs"])
            self.assertEqual(assets["positions"], pos)
            self.assertEqual(assets["triangles"], tris)
            self.assertEqual(len(assets["normals"]), 4)
            self.assertEqual(len(assets["uvs"]), 4)
            self.assertAlmostEqual(assets["normals"][0][2], 1.0)
            self.assertEqual(assets["uvs"][2], (1.0, 1.0))

            self.assertEqual(Path(assets["textures"]["baseColorTexture"]).read_bytes(), albedo_png)
            self.assertEqual(Path(assets["textures"]["normalTexture"]).read_bytes(), normal_png)
            self.assertEqual(
                Path(assets["textures"]["metallicRoughnessTexture"]).read_bytes(), mr_png
            )
            manifest = json.loads(Path(assets["manifest_path"]).read_text())
            self.assertEqual(manifest["vertices"], 4)
            self.assertEqual(manifest["triangles"], 2)
            fpsm_path = Path(assets["surface_mesh_path"])
            self.assertEqual(manifest["surface_mesh"], str(fpsm_path))
            raw_fpsm = fpsm_path.read_bytes()
            self.assertEqual(raw_fpsm[:8], b"FPSM0001")
            nv, nt, flags = struct.unpack_from("<III", raw_fpsm, 8)
            self.assertEqual((nv, nt, flags), (4, 2, 3))
            offset = 20
            pos_f = struct.unpack_from(f"<{nv * 3}f", raw_fpsm, offset)
            offset += nv * 12
            nrm_f = struct.unpack_from(f"<{nv * 3}f", raw_fpsm, offset)
            offset += nv * 12
            uv_f = struct.unpack_from(f"<{nv * 2}f", raw_fpsm, offset)
            offset += nv * 8
            idx_u = struct.unpack_from(f"<{nt * 3}I", raw_fpsm, offset)
            self.assertEqual(offset + nt * 12, len(raw_fpsm))
            self.assertAlmostEqual(pos_f[7], 2.0)
            self.assertAlmostEqual(nrm_f[2], 1.0)
            self.assertEqual(uv_f[4:6], (1.0, 1.0))
            self.assertEqual(idx_u, (0, 1, 2, 0, 2, 3))

    def test_bake_maps_cli_wiring_and_fpsm_without_optional_attrs(self):
        import types

        with tempfile.TemporaryDirectory(prefix="fp-fpsm-test-") as tmp:
            p = Path(tmp) / "minimal.fpsm"
            fit_body.write_fpsm(p, [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)], [(0, 1, 2)])
            raw = p.read_bytes()
            self.assertEqual(raw[:8], b"FPSM0001")
            nv, nt, flags = struct.unpack_from("<III", raw, 8)
            self.assertEqual((nv, nt, flags), (3, 1, 0))
            self.assertEqual(len(raw), 20 + 3 * 12 + 1 * 12)

            args = types.SimpleNamespace(
                fat=0.25,
                sex=None,
                height=None,
                wrap=True,
                keep_head=True,
                keep_feet=False,
                reach_m=None,
                rounds=None,
                min_cos=None,
                along_normal=None,
                face=True,
                face_warp=True,
                bake_maps=1024,
            )
            cmd = fit_body.build_fit_command(
                Path("/tmp/model.fpm"),
                Path("/tmp/out"),
                "hero",
                args,
                surface_assets_dir=Path("/tmp/out/hero-textures"),
            )
            self.assertIn("--surface-assets", cmd)
            self.assertEqual(cmd[cmd.index("--surface-assets") + 1], "/tmp/out/hero-textures")
            self.assertIn("--bake-maps", cmd)
            self.assertEqual(cmd[cmd.index("--bake-maps") + 1], "1024")
            self.assertIn("--face-warp", cmd)
            self.assertIn("--wrap", cmd)

            # Without surface_assets_dir (e.g. non-glTF input), bake flags are omitted.
            cmd_no_tex = fit_body.build_fit_command(Path("/tmp/model.fpm"), Path("/tmp/out"), "hero", args)
            self.assertNotIn("--bake-maps", cmd_no_tex)
            self.assertNotIn("--surface-assets", cmd_no_tex)

    def test_extract_gltf_data_uri_and_external_uri(self):
        albedo_png = _make_png_rgba(4, 4, lambda x, _y: (200, x * 50, 80, 255))
        normal_png = _make_png_rgba(4, 4, lambda _x, _y: (128, 128, 255, 255))
        raw_buf = struct.pack(
            "<9f6f3H",
            0, 0, 0, 1, 0, 0, 0, 1, 0,
            0, 0, 1, 0, 0, 1,
            0, 1, 2,
        )
        buf_b64 = base64.b64encode(raw_buf).decode("ascii")
        alb_b64 = base64.b64encode(albedo_png).decode("ascii")

        with tempfile.TemporaryDirectory(prefix="fp-gltf-test-") as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "ext_normal.png").write_bytes(normal_png)
            doc = {
                "asset": {"version": "2.0"},
                "nodes": [{"mesh": 0}],
                "buffers": [{"uri": f"data:application/octet-stream;base64,{buf_b64}", "byteLength": len(raw_buf)}],
                "bufferViews": [
                    {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                    {"buffer": 0, "byteOffset": 36, "byteLength": 24},
                    {"buffer": 0, "byteOffset": 60, "byteLength": 6},
                ],
                "accessors": [
                    {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                    {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2"},
                    {"bufferView": 2, "componentType": 5123, "count": 3, "type": "SCALAR"},
                ],
                "images": [
                    {"uri": f"data:image/png;base64,{alb_b64}"},
                    {"uri": "ext_normal.png"},
                ],
                "textures": [{"source": 0}, {"source": 1}],
                "materials": [
                    {
                        "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}},
                        "normalTexture": {"index": 1},
                    }
                ],
                "meshes": [
                    {
                        "primitives": [
                            {"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "material": 0}
                        ]
                    }
                ],
            }
            gltf_path = tmp_path / "tri.gltf"
            gltf_path.write_text(json.dumps(doc))
            assets = fit_body.extract_gltf_surface_assets(gltf_path, tmp_path / "out")
            self.assertFalse(assets["has_normals"])
            self.assertTrue(assets["has_uvs"])
            self.assertEqual(Path(assets["textures"]["baseColorTexture"]).read_bytes(), albedo_png)
            self.assertEqual(Path(assets["textures"]["normalTexture"]).read_bytes(), normal_png)

    def test_mirrored_node_normal_normalized_uv_and_uri_escape_guard(self):
        import math

        angle = math.radians(25.0)
        nx, ny = math.sin(angle), math.cos(angle)
        raw_buf = struct.pack(
            "<9f9f6H3H",
            0, 0, 0, 1, 0, 0, 0, 1, 0,
            nx, ny, 0.0, nx, ny, 0.0, nx, ny, 0.0,
            0, 0, 65535, 32768, 16384, 65535,
            0, 1, 2,
        )
        buf_b64 = base64.b64encode(raw_buf).decode("ascii")
        with tempfile.TemporaryDirectory(prefix="fp-gltf-hard-") as tmp:
            tmp_path = Path(tmp)
            doc = {
                "asset": {"version": "2.0"},
                "nodes": [{"mesh": 0, "scale": [-1.0, 1.0, 1.0]}],
                "buffers": [{"uri": f"data:application/octet-stream;base64,{buf_b64}", "byteLength": len(raw_buf)}],
                "bufferViews": [
                    {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                    {"buffer": 0, "byteOffset": 36, "byteLength": 36},
                    {"buffer": 0, "byteOffset": 72, "byteLength": 12},
                    {"buffer": 0, "byteOffset": 84, "byteLength": 6},
                ],
                "accessors": [
                    {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                    {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
                    {"bufferView": 2, "componentType": 5123, "normalized": True, "count": 3, "type": "VEC2"},
                    {"bufferView": 3, "componentType": 5123, "count": 3, "type": "SCALAR"},
                ],
                "meshes": [
                    {"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3}]}
                ],
            }
            gltf_path = tmp_path / "mirrored.gltf"
            gltf_path.write_text(json.dumps(doc))
            assets = fit_body.extract_gltf_surface_assets(gltf_path, tmp_path / "out")
            # Mirrored across X flips X component while keeping +Y outward orientation.
            self.assertAlmostEqual(assets["normals"][0][0], -nx, places=5)
            self.assertAlmostEqual(assets["normals"][0][1], ny, places=5)
            self.assertAlmostEqual(assets["uvs"][1][0], 1.0, places=5)
            self.assertAlmostEqual(assets["uvs"][1][1], 32768.0 / 65535.0, places=5)
            self.assertAlmostEqual(assets["uvs"][2][0], 16384.0 / 65535.0, places=5)

            # External URI escaping the glTF directory must be rejected.
            doc["images"] = [{"uri": "../escape.png"}]
            doc["textures"] = [{"source": 0}]
            doc["materials"] = [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}]
            doc["meshes"][0]["primitives"][0]["material"] = 0
            esc_path = tmp_path / "escape.gltf"
            esc_path.write_text(json.dumps(doc))
            with self.assertRaises(ValueError):
                fit_body.extract_gltf_surface_assets(esc_path, tmp_path / "out2")

    def test_relative_out_manifest_paths_and_multi_material_count(self):
        import os

        alb0 = _make_png_rgba(2, 2, lambda _x, _y: (255, 0, 0, 255))
        alb1 = _make_png_rgba(2, 2, lambda _x, _y: (0, 255, 0, 255))
        raw_buf = struct.pack(
            "<9f6f3H",
            0, 0, 0, 1, 0, 0, 0, 1, 0,
            0, 0, 1, 0, 0, 1,
            0, 1, 2,
        )
        buf_b64 = base64.b64encode(raw_buf).decode("ascii")
        a0_b64 = base64.b64encode(alb0).decode("ascii")
        a1_b64 = base64.b64encode(alb1).decode("ascii")

        with tempfile.TemporaryDirectory(prefix="fp-rel-test-") as tmp:
            tmp_path = Path(tmp)
            doc = {
                "asset": {"version": "2.0"},
                "nodes": [{"mesh": 0}],
                "buffers": [{"uri": f"data:application/octet-stream;base64,{buf_b64}", "byteLength": len(raw_buf)}],
                "bufferViews": [
                    {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                    {"buffer": 0, "byteOffset": 36, "byteLength": 24},
                    {"buffer": 0, "byteOffset": 60, "byteLength": 6},
                ],
                "accessors": [
                    {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                    {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2"},
                    {"bufferView": 2, "componentType": 5123, "count": 3, "type": "SCALAR"},
                ],
                "images": [
                    {"uri": f"data:image/png;base64,{a0_b64}"},
                    {"uri": f"data:image/png;base64,{a1_b64}"},
                ],
                "textures": [{"source": 0}, {"source": 1}],
                "materials": [
                    {"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}},
                    {"pbrMetallicRoughness": {"baseColorTexture": {"index": 1}}},
                ],
                "meshes": [
                    {
                        "primitives": [
                            {"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "material": 0},
                            {"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "material": 1},
                        ]
                    }
                ],
            }
            gltf_path = tmp_path / "multi.gltf"
            gltf_path.write_text(json.dumps(doc))
            prev_cwd = os.getcwd()
            try:
                os.chdir(tmp_path)
                rel_out = Path("out") / "hero-textures"
                assets = fit_body.extract_gltf_surface_assets(gltf_path, rel_out)
            finally:
                os.chdir(prev_cwd)

            manifest_path = tmp_path / rel_out / "surface_assets.json"
            manifest = json.loads(manifest_path.read_text())
            self.assertEqual(manifest["textures"]["baseColorTexture"], "baseColorTexture.png")
            self.assertEqual((manifest_path.parent / manifest["textures"]["baseColorTexture"]).read_bytes(), alb0)
            self.assertEqual(manifest["material_count"], 2)
            self.assertEqual(assets["material_count"], 2)
            self.assertEqual([tf["path"] for tf in manifest["texture_files"]], ["baseColorTexture.png", "baseColorTexture_1.png"])

    def test_auto_layers_cli_forwarding_override_and_summary(self):
        import types

        def mk_args(**overrides):
            base = dict(
                fat=None,
                auto_layers=False,
                sex=None,
                height=None,
                wrap=False,
                keep_head=False,
                keep_feet=False,
                reach_m=None,
                rounds=None,
                min_cos=None,
                along_normal=None,
                face=False,
                face_warp=False,
                bake_maps=None,
            )
            base.update(overrides)
            return types.SimpleNamespace(**base)

        # Default backward compatibility: no --auto-layers, default --fat 0.25.
        cmd_default = fit_body.build_fit_command(
            Path("/tmp/model.fpm"), Path("/tmp/out"), "hero", mk_args()
        )
        self.assertNotIn("--auto-layers", cmd_default)
        self.assertIn("--fat", cmd_default)
        self.assertEqual(cmd_default[cmd_default.index("--fat") + 1], "0.25")

        # --auto-layers alone: forwards --auto-layers and omits --fat so Rust infers it.
        cmd_auto = fit_body.build_fit_command(
            Path("/tmp/model.fpm"), Path("/tmp/out"), "hero", mk_args(auto_layers=True)
        )
        self.assertIn("--auto-layers", cmd_auto)
        self.assertNotIn("--fat", cmd_auto)

        # --auto-layers with explicit --fat: forwards both so explicit --fat overrides estimated fat.
        cmd_override = fit_body.build_fit_command(
            Path("/tmp/model.fpm"), Path("/tmp/out"), "hero", mk_args(auto_layers=True, fat=0.18)
        )
        self.assertIn("--auto-layers", cmd_override)
        self.assertIn("--fat", cmd_override)
        self.assertEqual(cmd_override[cmd_override.index("--fat") + 1], "0.18")

        # Summary includes body_fat and body_layers fields when present.
        with tempfile.TemporaryDirectory(prefix="fp-summary-test-") as tmp:
            out = Path(tmp)
            rep = {
                "name": "lean",
                "sex": 0.0,
                "height_m": 1.68,
                "mass_kg": 56.0,
                "body_fat": 0.112,
                "rms_cm": 0.42,
                "model": {"waist girth": 58.0},
                "ours": {"waist girth": 58.4},
                "gaps": {"torso": 0.4},
                "at_limit": [],
                "sliders": {"waist": -0.5},
                "body_layers": {"tone": 1.41, "brawn": -0.17, "flesh": -0.31},
            }
            (out / "lean-report.json").write_text(json.dumps(rep))
            fit_body.summarise(["lean"], out)
            csv_text = (out / "summary.csv").read_text()
            self.assertIn('"body_fat"', csv_text)
            self.assertIn('"tone"', csv_text)
            self.assertIn("0.112", csv_text)
            self.assertIn("1.41", csv_text)
            md_text = (out / "reach.md").read_text()
            self.assertIn("Estimated body layers", md_text)
            self.assertIn("0.112", md_text)


if __name__ == "__main__":
    unittest.main()
