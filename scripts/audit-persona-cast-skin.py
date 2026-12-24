#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Audit local cast textures and test a donor tile with a protected forearm mask."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


CAST = (
    ("lean", "Lean Athletic Woman", "b7ad3a06-aeb7-482a-9069-df6730ba92e9", "skin, gaze and body rig"),
    ("builder", "Bodybuilder Woman", "391ec2d9-c057-4de3-9795-6900836814a2", "skin, gaze and body rig"),
    ("pregnant", "Pregnant Woman", "3f781e5b-92cc-4325-8bd5-1408209b4066", "skin and live gaze"),
)
PORCELAIN = {
    "color": "9df2e63700578f3958c7c03f9a23b15d7ff3a04b5f088fba14e29c74a37982f0",
    "roughness": "2553a1abd1d780f47e6e4707ca475ebf57e49d10a3aa24c47c1601c3f585e3e0",
    "normal": "f7da09b9c5ec1138fa85721e0c07f57fbebf02ccdf74b8b4b79fceb0bd707be9",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Glb:
    def __init__(self, path):
        self.path = path
        self.data = path.read_bytes()
        magic, version, length, json_size, kind = struct.unpack_from("<4sIII4s", self.data)
        assert (magic, version, length, kind) == (b"glTF", 2, len(self.data), b"JSON")
        self.document = json.loads(self.data[20:20 + json_size])
        self.blob = memoryview(self.data)[28 + json_size:]

    def image(self, texture):
        doc = self.document
        source = doc["textures"][texture]["source"]
        view = doc["bufferViews"][doc["images"][source]["bufferView"]]
        start = view.get("byteOffset", 0)
        return bytes(self.blob[start:start + view["byteLength"]])

    def primitive(self, mesh=0):
        primitive, = self.document["meshes"][mesh]["primitives"]
        return primitive

    def read(self, index):
        field = self.document["accessors"][index]
        view = self.document["bufferViews"][field["bufferView"]]
        dtype = np.dtype({5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[field["componentType"]])
        width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[field["type"]]
        return np.ndarray(
            (field["count"], width), dtype=dtype, buffer=self.blob,
            offset=view.get("byteOffset", 0) + field.get("byteOffset", 0),
            strides=(view.get("byteStride", dtype.itemsize * width), dtype.itemsize),
        )

    def skin_maps(self, mesh=0):
        material = self.document["materials"][self.primitive(mesh)["material"]]
        pbr = material["pbrMetallicRoughness"]
        return {
            "color": self.image(pbr["baseColorTexture"]["index"]),
            "roughness": self.image(pbr["metallicRoughnessTexture"]["index"]),
            "normal": self.image(material["normalTexture"]["index"]),
        }


def pixels(data):
    with Image.open(io.BytesIO(data)) as image:
        return np.array(image.convert("RGB"))


def cast_paths(persona, label, stem, suffix):
    return (
        persona / "humanoit" / f"{stem}.glb",
        persona / "Persona-Tripo-Cast" / f"{label} - Humanoit {suffix}.glb",
    )


def compare_cast(persona, history, donor, key, label, stem, suffix):
    original, cast = map(Glb, cast_paths(persona, label, stem, suffix))
    previous = Glb(persona / "Persona-Tripo-Cast" / f"{label} - Humanoit skin and eyes.glb")
    source_maps, used_maps = original.skin_maps(), cast.skin_maps()
    assert used_maps == previous.skin_maps(), f"{label} current maps differ from the historical cook"
    report = {}
    with np.load(history / key / "texture-guard.npz") as masks:
        for role, raw in used_maps.items():
            before, after = pixels(source_maps[role]), pixels(raw)
            guard, eyes = masks[role], masks[f"eyes_{role}"]
            assert guard.shape == eyes.shape == after.shape[:2] and not (guard & eyes).any()
            stats = {
                "original_size_xy": list(before.shape[1::-1]),
                "current_size_xy": list(after.shape[1::-1]),
                "original_image_sha256": sha(source_maps[role]),
                "bound_image_sha256": sha(raw),
                "identical_to_historical_cook": True,
                "identical_to_unmapped_donor": raw == donor[role],
                "guarded_pixels": int(guard.sum()),
                "painted_eye_core_pixels": int(eyes.sum()),
            }
            if key != "pregnant":
                assert before.shape == after.shape
                assert np.array_equal(before[guard], after[guard]), f"{label} changed guarded {role}"
                changed = np.any(before != after, axis=-1)
                stats["changed_pixels"] = int(changed.sum())
                stats["changed_guarded_pixels"] = int((changed & guard).sum())
                stats["changed_eye_core_pixels"] = int((changed & eyes).sum())
                if role == "roughness":
                    assert np.array_equal(before[:, :, (0, 2)], after[:, :, (0, 2)])
            report[role] = stats
    return {
        "original_glb": {"name": original.path.name, "sha256": sha(original.data)},
        "cast_glb": {"name": cast.path.name, "sha256": sha(cast.data)},
        "maps": report,
    }


def forearm_test(persona, history, porcelain, output):
    key, *paths = CAST[0]
    original, cast = map(Glb, cast_paths(persona, *paths))
    base = pixels(cast.skin_maps()["color"])
    height, width, _ = base.shape
    primitive = original.primitive()
    position = original.read(primitive["attributes"]["POSITION"])
    uv = original.read(primitive["attributes"]["TEXCOORD_0"])
    indices = original.read(primitive["indices"]).reshape(-1, 3)
    # Screen-left exposed forearm. Every vertex of a triangle must fall inside
    # these measured limits on the original unit-height asset.
    eligible_vertex = (position[:, 0] < -0.17) & (position[:, 1] > 0.56) & (position[:, 1] < 0.64)
    eligible = eligible_vertex[indices].all(axis=1)
    assert eligible.any()
    coords = uv * [width, height] - 0.5
    allowed_image = Image.new("L", (width, height))
    excluded_image = Image.new("L", (width, height))
    allowed_draw, excluded_draw = ImageDraw.Draw(allowed_image), ImageDraw.Draw(excluded_image)
    for allowed, tri in zip(eligible, indices):
        (allowed_draw if allowed else excluded_draw).polygon([tuple(p) for p in coords[tri]], fill=255)
    allowed = np.asarray(allowed_image) != 0
    excluded = np.asarray(excluded_image) != 0
    with np.load(history / key / "texture-guard.npz") as masks:
        historical_guard = masks["color"] | masks["eyes_color"]
    available = allowed & ~excluded & ~historical_guard
    # Keep 12 pixels of clearance from every boundary, including UV overlaps.
    available_image = Image.fromarray(available.astype("u1") * 255)
    box = available_image.getbbox()
    assert box is not None
    left, top, right, bottom = box
    padded_box = left - 12, top - 12, right + 12, bottom + 12
    mask_image = Image.new("L", (width, height))
    eroded = available_image.crop(padded_box).filter(ImageFilter.MinFilter(25))
    mask_image.paste(eroded, padded_box[:2])
    mask = np.asarray(mask_image) != 0
    assert mask.any() and not (mask & excluded).any() and not (mask & historical_guard).any()
    y, x = np.nonzero(mask)
    tile = pixels(porcelain["color"])[256:768, 256:768].astype("f4")
    detail = (tile[y % len(tile), x % len(tile)] - tile.mean(axis=(0, 1))) * 0.18
    cooked = base.copy()
    cooked[mask] = np.rint(np.clip(base[mask] + detail, 0, 255)).astype("u1")
    changed = np.any(cooked != base, axis=-1)
    assert changed.any() and not (changed & ~mask).any()
    assert np.array_equal(cooked[historical_guard], base[historical_guard])
    assert sha(cast.path.read_bytes()) == sha(cast.data)
    assert sha(original.path.read_bytes()) == sha(original.data)
    x0, x1 = max(0, int(x.min()) - 8), min(width, int(x.max()) + 9)
    y0, y1 = max(0, int(y.min()) - 8), min(height, int(y.max()) + 9)
    for title, image in {
        "Current cast texture crop": Image.fromarray(base),
        "Soft Porcelain test crop": Image.fromarray(cooked),
        "Protected test mask crop": mask_image,
    }.items():
        image.crop((x0, y0, x1, y1)).save(output / f"{title}.png")
    return {
        "orientation": "screen-left forearm",
        "eligible_triangles": int(eligible.sum()),
        "mask_pixels": int(mask.sum()),
        "changed_pixels": int(changed.sum()),
        "protected_pixels": int((~mask).sum()),
        "changed_protected_pixels": int((changed & ~mask).sum()),
        "maximum_channel_delta": int(np.abs(cooked[mask].astype("i2") - base[mask]).max()),
        "crop_xyxy": [x0, y0, x1, y1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("persona", type=Path)
    parser.add_argument("historical_masks", type=Path)
    parser.add_argument("companion_library", type=Path)
    parser.add_argument("output", type=Path, help="new directory for local evidence only")
    arguments = parser.parse_args()
    donor = Glb(arguments.persona / "humanoit" / "Petite-01.glb")
    donor_maps = donor.skin_maps(mesh=6)
    porcelain = {role: (arguments.companion_library / name).read_bytes() for role, name in PORCELAIN.items()}
    assert all(sha(porcelain[role]) == digest for role, digest in PORCELAIN.items())
    receipt = {
        "donor": {"name": donor.path.name, "sha256": sha(donor.data)},
        "donor_bound_maps": {
            role: {"image_sha256": sha(data), "size_xy": list(pixels(data).shape[1::-1])}
            for role, data in donor_maps.items()
        },
        "installed_porcelain_sha256": PORCELAIN,
        "cast": {
            entry[1]: compare_cast(arguments.persona, arguments.historical_masks, donor_maps, *entry)
            for entry in CAST
        },
    }
    arguments.output.mkdir()
    receipt["isolated_forearm_test"] = forearm_test(
        arguments.persona, arguments.historical_masks, porcelain, arguments.output,
    )
    (arguments.output / "Cast skin audit.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt["isolated_forearm_test"], indent=2))


if __name__ == "__main__":
    main()
