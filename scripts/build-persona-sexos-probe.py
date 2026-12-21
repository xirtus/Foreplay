#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Build the Persona input probe with a local SexOS SDK checkout."""

import argparse
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tomllib


def bake_viewport_mesh(starter):
    """Copy the neutral glTF attributes needed by the native Silk viewport."""
    data = starter.read_bytes()
    magic, version, size, json_size, json_kind = struct.unpack_from("<4sIIII", data)
    if (magic, version, size, json_kind) != (b"glTF", 2, len(data), 0x4E4F534A):
        raise ValueError("The starter must be a self-contained GLB 2.0 file")
    end_json = 20 + json_size
    bin_size, bin_kind = struct.unpack_from("<II", data, end_json)
    if bin_kind != 0x004E4942 or end_json + 8 + bin_size != len(data):
        raise ValueError("Expected one embedded starter buffer")
    document = json.loads(data[20:end_json])
    binary = memoryview(data)[end_json + 8:]

    def read_accessor(index, components, kind):
        accessor = document["accessors"][index]
        component = accessor["componentType"]
        if component not in kind or accessor["type"] != components or "sparse" in accessor:
            raise ValueError("Unexpected starter accessor type")
        element = struct.Struct("<" + kind[component])
        view = document["bufferViews"][accessor["bufferView"]]
        stride = view.get("byteStride", element.size)
        first = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        if view["buffer"] != 0 or stride < element.size:
            raise ValueError("Invalid starter accessor layout")
        return [element.unpack_from(binary, first + i * stride) for i in range(accessor["count"])]

    vertices = bytearray()
    indices = bytearray()
    vertex_count = 0
    for mesh in document["meshes"]:
        for primitive in mesh["primitives"]:
            if primitive.get("mode", 4) != 4:
                raise ValueError("Expected indexed starter triangles")
            attributes = primitive["attributes"]
            positions = read_accessor(attributes["POSITION"], "VEC3", {5126: "3f"})
            normals = read_accessor(attributes["NORMAL"], "VEC3", {5126: "3f"})
            material = document["materials"][primitive["material"]]
            color = material["pbrMetallicRoughness"].get("baseColorFactor", [1, 1, 1, 1])
            for position, normal in zip(positions, normals, strict=True):
                vertices.extend(struct.pack("<10f", *position, *normal, *color))
            elements = read_accessor(primitive["indices"], "SCALAR", {5123: "H", 5125: "I"})
            if len(elements) % 3 or any(i >= len(positions) for (i,) in elements):
                raise ValueError("Invalid starter triangle index")
            for (value,) in elements:
                indices.extend(struct.pack("<I", value + vertex_count))
            vertex_count += len(positions)
    return struct.pack("<II", vertex_count, len(indices) // 12) + vertices + indices


def build(sdk, output, host, starter, portable):
    source = Path(__file__).resolve().with_name("verify-persona-sexos.rs")
    manifest = output / "Cargo.toml"
    (output / "Starter.mesh").write_bytes(bake_viewport_mesh(starter) if starter else b"")
    if portable:
        shutil.copyfile(starter, output / "Starter.glb")
    package_root = source.parent.parent / "crates"
    features = "[features]\nportable = [\"dep:foreplay-ir\", \"dep:foreplay-persona\", \"dep:super-persona\"]"
    production = "\n".join(
        f'{name} = {{ path = {json.dumps(str(package_root / name))}, optional = true }}'
        for name in ("foreplay-ir", "foreplay-persona", "super-persona")
    ) if portable else ""
    features = features if portable else "[features]\nportable = []"
    manifest.write_text(f"""[workspace]
[package]
name = "persona-silk-probe"
version = "0.1.0"
edition = "2024"
[[bin]]
name = "persona-silk-probe"
path = {json.dumps(str(source))}
[dependencies]
{production}
bevy_math = {{ version = "0.20.1", features = ["serialize"] }}
bytemuck = {{ version = "1.25", features = ["derive"] }}
serde = {{ version = "1", features = ["derive"] }}
serde_json = "1"
thiserror = "2"
[target.'cfg(target_os = "hermit")'.dependencies]
sex-egui = {{ path = {json.dumps(str(sdk / 'crates/sex-egui'))} }}
[profile.release]
opt-level = 2
strip = true
panic = "abort"
{features}
""")
    with (sdk / "rust-toolchain.toml").open("rb") as toolchain_file:
        toolchain = tomllib.load(toolchain_file)["toolchain"]["channel"]
    command = [
        "cargo", f"+{toolchain}", "run" if host else "build", "--offline",
        "--manifest-path", str(manifest), "--release",
    ]
    if portable:
        command += ["--features", "portable"]
    env = os.environ.copy()
    if not host:
        std_source = subprocess.check_output(
            [sys.executable, "scripts/sex_std_source.py", str(output / "std")],
            cwd=sdk, text=True,
        ).strip()
        env["__CARGO_TESTS_ONLY_SRC_ROOT"] = std_source
        command += [
            "--target", str(sdk / "x86_64-sex-std.json"),
            "-Z", "build-std=std,panic_abort", "-Z", "build-std-features=compiler-builtins-mem",
            "-Z", "json-target-spec",
        ]
    subprocess.run(command, cwd=sdk, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sdk", type=Path)
    parser.add_argument("output", type=Path, help="new, dedicated build directory")
    parser.add_argument("--host", action="store_true", help="run the host numerical oracle")
    parser.add_argument("--starter", type=Path, help="licensed, self-contained MHR Studio Shorts fixture to render")
    parser.add_argument("--portable", action="store_true", help="enable the guest's private project round trip")
    args = parser.parse_args()
    if args.portable and (args.host or args.starter is None):
        parser.error("--portable requires a native SDK build and --starter")
    try:
        sdk = args.sdk.resolve(strict=True)
        output = args.output.resolve()
        output.mkdir(parents=False)
        build(sdk, output, args.host, args.starter, args.portable)
    except (OSError, ValueError, KeyError, IndexError, struct.error, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
