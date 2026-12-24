# SPDX-License-Identifier: GPL-3.0-only
"""Render the shared Rainline snow triangle fixtures in Houdini's Mantra.

Run with a licensed Houdini installation that ships Mantra:
    hython scripts/review/rainline_snow_houdini.py comparison-fixture.json OUTPUT

Use --validate with ordinary Python to check geometry and camera math.
This is a static cross-renderer appearance comparison. Rainline generates
the fixture, and Houdini supplies its own neutral lighting and shading.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import sys
from tempfile import TemporaryDirectory


APERTURE_MM = 41.4214
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def normalized(vector):
    length = math.hypot(*vector)
    if not math.isfinite(length) or length <= 1e-8:
        raise ValueError("look-at needs a finite direction distinct from world up")
    return tuple(x / length for x in vector)


def look_at(eye, target):
    forward = normalized(tuple(t - e for e, t in zip(eye, target)))
    right = normalized(cross(forward, (0.0, 1.0, 0.0)))
    up = cross(right, forward)
    # HOM row vectors, Y up, camera looks down its local negative Z.
    return (*right, 0.0, *up, 0.0, *(-x for x in forward), 0.0, *eye, 1.0)


def focal_length(fov_y, resolution):
    width, height = resolution
    half_horizontal = math.tan(math.radians(fov_y) / 2) * width / height
    return APERTURE_MM / (2 * half_horizontal)


def finite_vec3(value):
    return len(value) == 3 and all(math.isfinite(x) for x in value)


def validate(data):
    resolution = data["resolution"]
    if len(resolution) != 2 or any(type(x) is not int or x <= 0 for x in resolution):
        raise ValueError("resolution must contain two positive integers")
    if not finite_vec3(data["sun_direction"]):
        raise ValueError("sun direction must be a finite vector")
    look_at(data["sun_direction"], (0.0, 0.0, 0.0))
    summaries = {}
    if not data["shots"]:
        raise ValueError("no shots in the fixture")
    for shot in data["shots"]:
        name = shot["name"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in summaries:
            raise ValueError(f"invalid or duplicate shot name {name!r}")
        if not all(finite_vec3(shot[k]) for k in ("eye", "target")):
            raise ValueError(f"{name}: invalid camera position")
        if not 0 < shot["fov_deg"] < 180:
            raise ValueError(f"{name}: invalid vertical FOV")
        transform = look_at(shot["eye"], shot["target"])
        if not shot["layers"]:
            raise ValueError(f"{name}: no triangle layers")
        counts = []
        for layer in shot["layers"]:
            vertices, normals, triangles = (layer[k] for k in ("vertices", "normals", "triangles"))
            if (not vertices or len(vertices) != len(normals)
                    or not all(finite_vec3(v) for v in vertices)
                    or not all(finite_vec3(n) for n in normals)):
                raise ValueError(f"{name}: invalid vertex or normal buffers")
            if not triangles or any(
                len(triangle) != 3 or any(type(i) is not int or not 0 <= i < len(vertices)
                                          for i in triangle)
                for triangle in triangles
            ):
                raise ValueError(f"{name}: invalid triangle indices")
            if (not finite_vec3(layer["albedo"]) or not all(0 <= x <= 1 for x in layer["albedo"])
                    or not 0 <= layer["roughness"] <= 1):
                raise ValueError(f"{name}: invalid material parameters")
            counts.append({"material": layer["material"], "triangles": len(triangles)})
        summaries[name] = {
            "fixture": name, "resolution": resolution,
            "eye_m": shot["eye"], "target_m": shot["target"],
            "vertical_fov_deg": shot["fov_deg"], "camera_to_world": transform,
            "horizontal_aperture_mm": APERTURE_MM,
            "focal_length_mm": focal_length(shot["fov_deg"], resolution),
            "layers": counts,
        }
    return summaries


def add_light(hou, objects, name, direction, intensity):
    light = objects.createNode("hlight", name)
    light.setWorldTransform(hou.Matrix4(look_at(direction, (0.0, 0.0, 0.0))))
    kind = light.parm("light_type")
    kind.set(kind.menuLabels().index("Distant"))
    light.parm("light_intensity").set(intensity)


def add_layer(hou, objects, matnet, layer, index, workspace):
    material = matnet.createNode("principledshader::2.0", f"surface_{index}")
    material.parmTuple("basecolor").set(layer["albedo"])
    material.parm("rough").set(layer["roughness"])
    material.setMaterialFlag(True)

    geometry = hou.Geometry()
    geometry.createPoints(tuple(tuple(p) for p in layer["vertices"]))
    geometry.addAttrib(hou.attribType.Point, "N", (0.0, 1.0, 0.0), transform_as_normal=True)
    geometry.setPointFloatAttribValues("N", [x for n in layer["normals"] for x in n])
    # Houdini's native geometry uses clockwise winding for outward normals.
    geometry.createPolygons(tuple((a, c, b) for a, b, c in layer["triangles"]))
    geometry.addAttrib(hou.attribType.Prim, "shop_materialpath", "")
    geometry.setPrimStringAttribValues(
        "shop_materialpath", [material.path()] * len(layer["triangles"]))
    mesh_path = workspace / f"layer_{index}.bgeo.sc"
    geometry.saveToFile(str(mesh_path))

    obj = objects.createNode("geo", f"layer_{index}", run_init_scripts=False)
    reader = obj.createNode("file", "fixture")
    reader.parm("file").set(str(mesh_path))
    reader.setDisplayFlag(True)
    reader.setRenderFlag(True)


def render(hou, data, summaries, output, receipt):
    with TemporaryDirectory(prefix="rainline-houdini-") as temp:
        workspace = Path(temp)
        for shot in data["shots"]:
            hou.hipFile.clear(suppress_save_prompt=True)
            objects, matnet = hou.node("/obj"), hou.node("/mat")
            camera = objects.createNode("cam", "comparison_camera")
            spec = summaries[shot["name"]]
            camera.setWorldTransform(hou.Matrix4(spec["camera_to_world"]))
            width, height = spec["resolution"]
            camera.setParms({"resx": width, "resy": height, "aspect": 1.0,
                             "aperture": APERTURE_MM, "focal": spec["focal_length_mm"]})
            for index, layer in enumerate(shot["layers"]):
                add_layer(hou, objects, matnet, layer, index, workspace)
            add_light(hou, objects, "neutral_key", data["sun_direction"], 1.7)
            add_light(hou, objects, "neutral_fill", (0.5, 1.0, -0.5), 0.42)
            rop = hou.node("/out").createNode("ifd", "comparison_mantra")
            filename = f"houdini-{shot['name']}.png"
            image = workspace / filename
            rop.setParms({"camera": camera.path(), "vm_picture": str(image)})
            rop.render(frame_range=(1, 1), verbose=True)
            with image.open("rb") as file:
                header = file.read(24)
            if (len(header) != 24 or header[:8] != PNG_SIGNATURE
                    or struct.unpack(">II", header[16:24]) != (width, height)):
                raise RuntimeError(f"Mantra produced an invalid {width}x{height} PNG for {shot['name']}")
            (output / filename).write_bytes(image.read_bytes())
            receipt["captures"].append(dict(spec, file=filename))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    if not args.output and not args.validate:
        parser.error("output is required for rendering")

    fixture_bytes = args.fixture.read_bytes()
    data = json.loads(fixture_bytes)
    summaries = validate(data)
    if args.validate:
        print(json.dumps(list(summaries.values()), indent=2))
        return 0

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    receipt = {
        "engine": None, "error": None, "captures": [], "status": "blocked",
        "fixture_sha256": hashlib.sha256(fixture_bytes).hexdigest(),
        "method": "Houdini Mantra, shared static triangle buffers and matched camera, neutral lighting",
    }
    try:
        import hou

        receipt["engine"] = hou.applicationVersionString()
        if hou.nodeType(hou.ropNodeTypeCategory(), "ifd") is None:
            raise RuntimeError("no Mantra output driver in this Houdini installation")
        render(hou, data, summaries, output, receipt)
        receipt["status"] = "rendered"
    except ImportError as error:
        receipt["error"] = f"Houdini Python is unavailable. Run under a licensed hython. {error}"
    except Exception as error:
        receipt["status"] = "failed"
        receipt["error"] = str(error)
    (output / "houdini-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    if receipt["error"]:
        print(receipt["error"], file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
