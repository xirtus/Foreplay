#!/usr/bin/env python3
"""Run exported Coastal Temple compute shaders in an isolated Chromium profile."""

import argparse
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import shutil
import struct
import subprocess
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def find_browser():
    cache = Path.home() / "Library/Caches/ms-playwright"
    chromium = sorted(cache.glob(
        "chromium-*/chrome-mac-*/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"
    ))
    for path in [
        *reversed(chromium),
        Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
        Path("/Applications/Brave Browser.app/Contents/MacOS/Brave Browser"),
    ]:
        if path.is_file():
            return str(path)
    for name in ("google-chrome", "chromium", "chromium-browser", "brave-browser"):
        if path := shutil.which(name):
            return path
    raise SystemExit("Specify --browser /path/to/chromium")


PROBE_FILES = ("probe.bin", "probe-reference.bin", "probes.json")
PROBE_NAMES = ("detail", "materials", "lights", "ocean", "geometry", "motionAudio",
               "clothHidden", "clothOutput", "clothLut", "brassHidden", "brassOutput",
               "brassLut", "surfaces", "sky", "skeleton", "motion", "voices", "score")


def check_plan(assets):
    """The native verifier also regenerates and byte-compares the entire plan."""
    plans = json.loads(assets["probes.json"])
    for kind, source, alternate in (("packed", "banks.bin", "probe.bin"),
                                     ("reference", "reference.bin", "probe-reference.bin")):
        names = PROBE_NAMES + (("referenceSkyRed",) if kind == "reference" else ())
        plan = plans.get(kind, [])
        if [spec.get("name") for spec in plan] != list(names):
            raise ValueError(f"Incomplete {kind} probe plan")
        original, changed = assets[source], assets[alternate]
        if len(original) != len(changed):
            raise ValueError(f"Invalid {kind} alternative scene length")
        for spec in plan:
            offset, size = spec.get("offset"), spec.get("size")
            if (type(offset) is not int or type(size) is not int or offset < 0 or size <= 0
                    or offset % 4 or size % 4 or offset + size > len(original)
                    or original[offset:offset+size] == changed[offset:offset+size]):
                raise ValueError(f"Invalid or unchanged {kind} probe {spec['name']}")


def inputs(directory, *, verification=True):
    assets = {name: (directory / name).read_bytes() for name in (
        "manifest.json", "banks.bin", "frames.bin", "geometry.wgsl", "shade.wgsl", "full.wgsl"
    )}
    if verification and ((directory / "reference.wgsl").exists() or (directory / "reference.bin").exists()):
        for name in ("reference.wgsl", "reference.bin"):
            assets[name] = (directory / name).read_bytes()
    manifest = json.loads(assets["manifest.json"])
    walk_names = ("walk.wgsl", "walk.bin", "walk.expected")
    if verification and any((directory / name).exists() for name in walk_names):
        for name in walk_names:
            assets[name] = (directory / name).read_bytes()
        if len(assets["walk.bin"]) != 8192 or len(assets["walk.expected"]) != 32000:
            raise ValueError("Invalid 1000-tick walk input or expected length")
    elif not verification and (directory / "walk.bin").is_file():
        assets["walk.bin"] = (directory / "walk.bin").read_bytes()
        if len(assets["walk.bin"]) != 8192:
            raise ValueError("Invalid collision course length")
    if verification and ("bankBytes" in manifest or any((directory / name).exists() for name in PROBE_FILES)):
        if manifest.get("bankBytes") != [4096, 6144, 4096, 8192, 8192, 2048]:
            raise ValueError("Invalid probe bank layout")
        if "reference.bin" not in assets or not all((directory / name).is_file() for name in PROBE_FILES):
            raise ValueError("Missing probes or reference scene")
        for name in PROBE_FILES:
            assets[name] = (directory / name).read_bytes()
        check_plan(assets)
    w, h, n = (manifest[key] for key in ("width", "height", "frameCount"))
    if any(type(x) is not int or x <= 0 for x in (w, h, n)):
        raise ValueError("Invalid dimensions or frameCount")
    if not 256 <= w * h <= 0xFFFFFFFF:
        raise ValueError("Temple requires at least one pixel per audio sample")
    # Pre-tiling exports include their old 8x8 shaders and no tileSize.
    tile = manifest.get("tileSize", 8)
    if type(tile) is not int or tile not in (8, 16):
        raise ValueError("Invalid dispatch tileSize")
    groups = [(w + tile - 1) // tile, (h + tile - 1) // tile, 1]
    if manifest["workgroups"] != groups or manifest["scratchBytes"] != w * h * 48:
        raise ValueError("Invalid dispatch dimensions or scratchBytes")
    if "reference.bin" in assets:
        # The reference expands every continuous field to f32. Check the
        # already-f32 modal bank and the discrete meshlet codes verbatim.
        shared = assets["banks.bin"][7680 * 4:]
        reference = assets["reference.bin"]
        if (len(reference) != 17709 * 4 or not reference.startswith(shared)
                or any(struct.unpack_from("<I", reference, 4 * (16238 + 7*i))[0] !=
                       struct.unpack_from("<H", assets["banks.bin"], 4 * (6839 + 4*i))[0]
                       for i in range(211))):
            raise ValueError("The reference and packed scene banks differ")
    if len(assets["banks.bin"]) != 32768 or len(assets["frames.bin"]) != n * 32:
        raise ValueError("Expected 32768 bank bytes and 32 bytes per frame")
    for i, (width, height, *values) in enumerate(struct.iter_unpack("<II6f", assets["frames.bin"])):
        if (width, height) != (w, h) or not all(map(math.isfinite, values)):
            raise ValueError(f"Invalid frame uniforms at frame {i}")
    sizes = {
        f"webgpu{profile}.{ext}": length
        for profile in (16, 32, "Ref")
        for ext, length in (("rgba", w * h * 4 * n), ("f32", 256 * 4 * n))
    }
    if verification and "walk.bin" in assets:
        sizes["webgpu.walk"] = 32000
    return assets, sizes


def export_player(assets, output):
    """Inline the same kernels and playback code used by the loopback player."""
    page = Path(__file__).with_name("player.html").read_text()
    module = Path(__file__).with_name("temple.js").read_text()
    sources = {
        name: base64.b64encode(data).decode("ascii")
        for name, data in assets.items()
        if name in {"manifest.json", "banks.bin", "frames.bin", "walk.bin",
                    "geometry.wgsl", "shade.wgsl", "full.wgsl"}
    }
    # Only base64 data and fixed names enter the inline script. WGSL and
    # metadata are decoded as bytes, never interpolated as JavaScript.
    renderer = 'import {openScene, request} from "./temple.js";'
    gameplay = 'import {newWalker, stepWalk, soundscape} from "./play.mjs";'
    if page.count(renderer) != 1 or page.count(gameplay) != 1:
        raise ValueError("Player module import changed")
    inline = "const embedded = " + json.dumps(sources) + ";\n" + module
    play = Path(__file__).with_name("play.mjs").read_text()
    output.write_text(page.replace(renderer, inline).replace(gameplay, play), encoding="utf-8")
    print(f"Wrote {output} ({output.stat().st_size} bytes)")


def execute(args):
    # Never let a failed launch leave a previous success report in place.
    report_path = args.directory / "webgpu.json"
    if not (args.serve or args.html):
        report_path.write_text(json.dumps({"error": "WebGPU run incomplete"}))
        (args.directory / "verification.json").write_text(json.dumps({"passed": False, "status": "incomplete"}))
    assets, sizes = inputs(args.directory, verification=not (args.serve or args.html))
    if args.html:
        export_player(assets, args.html)
        return
    token = "/" + secrets.token_hex(20) + "/"
    page = Path(__file__).with_name("player.html" if args.serve else "index.html").read_bytes()
    module = Path(__file__).with_name("temple.js").read_bytes()
    config = json.dumps({
        "reference": "reference.bin" in assets,
        "probe": "probe.bin" in assets,
        "walk": "walk.bin" in assets,
    }).encode()
    received = {}
    done = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, data=b"", content_type="application/octet-stream"):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == token or (args.serve and self.path == token + "?profile=16"):
                self.reply(page, "text/html; charset=utf-8")
            elif self.path == token + "temple.js":
                self.reply(module, "text/javascript; charset=utf-8")
            elif args.serve and self.path == token + "play.mjs":
                self.reply(Path(__file__).with_name("play.mjs").read_bytes(), "text/javascript; charset=utf-8")
            elif self.path == token + "config.json":
                self.reply(config, "application/json")
            elif self.path.startswith(token) and (name := self.path[len(token):]) in assets:
                self.reply(assets[name])
            else:
                self.send_error(404)

        def do_POST(self):
            name = self.path.removeprefix(token)
            if args.serve or not self.path.startswith(token) or self.headers.get("Origin") != origin:
                return self.send_error(403)
            size = int(self.headers.get("Content-Length", "-1"))
            if not (name == "webgpu.json" and 0 < size <= 65536) and sizes.get(name) != size:
                return self.send_error(400)
            data = self.rfile.read(size)
            if len(data) != size:
                return self.send_error(400)
            received[name] = data
            self.reply()
            if name == "webgpu.json":
                done.set()

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server, tempfile.TemporaryDirectory() as profile:
        origin = f"http://127.0.0.1:{server.server_port}"
        if args.serve:
            print("Open the local player in a WebGPU browser. Press Ctrl+C to stop.", flush=True)
            print(origin + token, flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            return
        threading.Thread(target=server.serve_forever, daemon=True).start()
        cmd = [args.browser or find_browser(), f"--user-data-dir={profile}", "--headless=new",
               "--no-first-run", "--no-default-browser-check", "--disable-background-networking",
               "--enable-gpu", origin + token]
        with subprocess.Popen(cmd) as browser:
            try:
                for _ in range(args.timeout):
                    if done.wait(1):
                        break
                    if browser.poll() is not None:
                        raise SystemExit("Browser exited without returning GPU results")
                else:
                    raise SystemExit("Browser GPU run timed out")
            finally:
                browser.terminate()
                try:
                    browser.wait(5)
                except subprocess.TimeoutExpired:
                    browser.kill()
                server.shutdown()

    result = json.loads(received.pop("webgpu.json"))
    if "walk.bin" in assets and not result.get("error"):
        if result.get("verifiedWalkTicks") != 1000 or received.get("webgpu.walk") != assets["walk.expected"]:
            result["error"] = "Walk readback does not match the 1000-tick reference"
            result.pop("verifiedWalkTicks", None)
    if "probes.json" in assets and not result.get("error"):
        plans = json.loads(assets["probes.json"])
        for profile in (*result.get("profiles", []), "Ref"):
            plan = plans["reference" if profile == "Ref" else "packed"]
            rows = result.get("measurements", {}).get(str(profile), {}).get("bankProbes", [])
            if (profile not in result["profiles"] or len(plan) != len(rows)
                    or any(not spec.items() <= row.items() for spec, row in zip(plan, rows))):
                result["error"] = f"Incomplete WebGPU probe evidence for {profile}"
                break
    result["inputs"] = {name: hashlib.sha256(data).hexdigest() for name, data in assets.items()}
    result["outputs"] = {name: hashlib.sha256(data).hexdigest() for name, data in received.items()}
    report = json.dumps(result, indent=2) + "\n"
    print(report, end="")
    for name, data in received.items():
        (args.directory / name).write_bytes(data)
    report_path.write_text(report)
    if result.get("error") or result.get("repeatIdentical") is not True:
        raise SystemExit("GPU run failed")
    for profile in result["profiles"]:
        if any(f"webgpu{profile}.{ext}" not in received for ext in ("rgba", "f32")):
            raise SystemExit(f"Missing readback for {profile} KiB profile")
    if 16 not in result["profiles"] or (args.require_32 and 32 not in result["profiles"]):
        raise SystemExit("Required workgroup storage unavailable")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="native export directory, also receives webgpu* outputs")
    parser.add_argument("--browser", default=os.environ.get("CHROME_BIN"), help="Chromium executable")
    parser.add_argument("--timeout", type=int, default=120, help="timeout in seconds")
    parser.add_argument("--require-32", action="store_true", help="fail if 32 KiB is unavailable")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--serve", action="store_true", help="serve interactive player instead of readback")
    mode.add_argument("--html", type=Path, metavar="FILE", help="export a self-contained player instead of readback")
    execute(parser.parse_args())
