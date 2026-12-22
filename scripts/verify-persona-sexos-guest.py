#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Launch and drive the Persona body probe in a disposable offline SexOS guest."""
import argparse
import hashlib
from pathlib import Path
import json
import os
import re
import sys
import time

parser = argparse.ArgumentParser(description=__doc__)
for name in ("sdk", "executable", "iso", "out"):
    parser.add_argument(name, type=Path)
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--mesh", action="store_true", help="require the shaded starter, front and profile")
mode.add_argument("--portable", action="store_true", help="export a scoped character and reopen after guest reboot")
args = parser.parse_args()
sdk, executable, iso, out = (getattr(args, name).resolve() for name in ("sdk", "executable", "iso", "out"))
sys.path.insert(0, str(sdk / "scripts"))
from install_program import install
from quil_autosave_gate import boot

out.mkdir()
disk = out / "nvme.img"
with disk.open("xb") as image:
    image.truncate(256 * 1024 * 1024)
install(disk, [("persona-probe", executable.read_bytes())])
os.environ["SEXOS_GATE_MEMORY"] = "1536M"
os.environ["SEXOS_GATE_BOUND"] = "420"
os.environ["SEXOS_GATE_NIC"] = "-nic none"
frame_pattern = (r"\[egui.frame\] n=(\d+) w=[1-9]\d+ h=[1-9]\d+ meshes=[1-9]\d* "
                 r"triangles=([1-9]\d*) pixels=[1-9]\d* ms=(\d+)")
maximized_frame_pattern = frame_pattern.replace(r"w=[1-9]\d+ h=[1-9]\d+", r"w=[1-9]\d{3,} h=[4-9]\d{2,}")


def launch(guest, cold=False):
    # Silk can restore the app and bind its folder before the command console
    # is ready. Those receipts belong to this new boot and remain authoritative.
    if cold and re.search(r"\[files.program.bound\] .* root=/data/persona-probe\b", guest["text"]()):
        start = 0
    else:
        guest["focus"](153)
        qmp = guest["q"]
        start = 0 if cold else guest["size"]()
        for key in "run persona-probe":
            qmp.key({" ": "spc", "-": "minus"}.get(key, key))
            time.sleep(0.08)
        qmp.key("ret")
    failure = r"\[app.program.rejected\][^\n]+|\[persona.silk.project.error\][^\n]+"
    ready = guest["wait"](r"\[egui.ready\] target=(\d+) task=(\d+) scale=1|" + failure, start, 180)
    if ready[1] is None:
        raise RuntimeError(ready[0])
    frame = guest["wait"](frame_pattern, start, 60)
    assert frame[1] == "1", frame[0]
    return start, ready, frame


def portable_session(cold):
    guest = boot(iso, disk, out, "persona-reopened" if cold else "persona-export", "1280x800")
    try:
        start, ready, frame = launch(guest, cold=cold)
        scope = guest["wait"](rf"\[files.program.bound\] target={ready[1]} task={ready[2]} root=/data/persona-probe", start)
        launched = guest["wait"](rf"\[shell.program.launch\] target={ready[1]} task={ready[2]} surface=(\d+)", start)
        state = "relocated=true revision=2 height_cm=\\+5" if cold else "relocated=false revision=1 height_cm=\\+0"
        opened = guest["wait"](rf"\[persona.silk.project.open\] {state} authored_blink=0\.25 instance_blink=0\.625 source=([a-f0-9]{{64}})", start)
        guest["focus"](int(launched[1]))
        qmp = guest["q"]
        receipt = {"scope": scope[0], "project": opened[0], "source_sha256": opened[1]}
        if not cold:
            guest["key"]("up", r"\[persona.silk.edit\] height_cm=\+5 moved_vertices=17861 max_displacement_mm=50\.000")
            result = guest["key"]("s", r"\[persona.silk.project.saved\] revision=2 height_cm=\+5 original_preserved=1 history_preserved=1 missing_refused=1 source=([a-f0-9]{64})|\[persona.silk.project.error\][^\n]+")
            assert result[1] == opened[1], result[0]
            receipt["saved"] = result[0]
        else:
            tiled = guest["wait"](rf"\[shell.tile.apply\] sid={launched[1]} x=(-?\d+) y=(-?\d+) w=(\d+) h=(\d+)", start)
            x, y, width, height = map(int, tiled.groups())
            assert int(frame[2]) >= 39_550, frame[0]
            capture_mesh_view(qmp, "reopened", lambda view: view["width"] > 65,
                              crop=(x + 234, y + 26, x + width - 7, y + height - 7))
            receipt["capture_sha256"] = hashlib.sha256((out / "reopened.ppm").read_bytes()).hexdigest()
        start = guest["size"]()
        qmp.key("f11")
        guest["wait"](rf"\[egui.closed\] target={ready[1]} task={ready[2]} frames=\d+", start)
        guest["wait"](rf"\[app.private.retired\] target={ready[1]} task={ready[2]} ", start)
        return receipt
    finally:
        guest["stop"]()


def capture_mesh_view(qmp, name, accept, crop=(60, 210, 320, 520)):
    """Wait for the composited viewport pixels, which can lag the app's paint receipt."""
    path = out / f"{name}.ppm"
    deadline = time.monotonic() + 15
    x0, y0, x1, y1 = crop
    width = x1 - x0
    while time.monotonic() < deadline:
        qmp.cmd("screendump", {"filename": str(path)})
        magic, dimensions, depth, rgb = path.read_bytes().split(b"\n", 3)
        assert (magic, dimensions, depth) == (b"P6", b"1280 800", b"255")
        # The plot occupies the left pane of this fixture. A warm swatch selects
        # the starter surface and excludes the surrounding blue-gray chrome.
        pixels = b"".join(rgb[(y * 1280 + x0) * 3:(y * 1280 + x1) * 3] for y in range(y0, y1))
        surface = [(offset % width, offset // width)
                   for offset, (r, g, b) in enumerate(zip(pixels[::3], pixels[1::3], pixels[2::3]))
                   if r > 35 and r > g * 1.14 and g > b * 1.05]
        if len(surface) > 800:
            left = min(x for x, _ in surface)
            right = max(x for x, _ in surface)
            top = min(y for _, y in surface)
            view = {"pixels": pixels, "width": right - left + 1, "top": top}
            if accept(view):
                return view
        time.sleep(0.2)
    raise TimeoutError(f"The composited Persona mesh did not reach its expected {name} view")


if args.portable:
    written = portable_session(cold=False)
    reopened = portable_session(cold=True)
    assert written["source_sha256"] == reopened["source_sha256"]
    portable_receipt = {"passed": True, "nic": "none", "export": written, "cold_reopen": reopened}
    (out / "receipt.json").write_text(json.dumps(portable_receipt, indent=2) + "\n")
    print(json.dumps(portable_receipt))
    sys.exit(0)


guest = boot(iso, disk, out, "persona", "1280x800")
try:
    start, ready, first_frame = launch(guest)
    qmp = guest["q"]
    mesh = guest["wait"](r"\[persona.silk.mesh\] vertices=(\d+) triangles=(\d+)", start) if args.mesh else None
    if mesh:
        vertices, triangles = map(int, mesh.groups())
        assert vertices > 10_000 and triangles > 20_000, mesh[0]
    surface = re.search(rf"app: App::Program, ordinal: \d+, target: {ready[1]}, surface: (\d+)", (sdk / "crates/sex-pdx/src/app_catalog.rs").read_text())
    guest["focus"](int(surface[1]))
    if mesh:
        front_frame = guest["chord"]("alt", "f10", maximized_frame_pattern)
        assert int(front_frame[2]) >= triangles, front_frame[0]
        neutral_view = capture_mesh_view(qmp, "neutral", lambda view: view["width"] > 180)
    else:
        qmp.cmd("screendump", {"filename": str(out / "neutral.ppm")})
    start = guest["size"]()
    qmp.key("up")
    edited = guest["wait"](r"\[persona.silk.edit\] height_cm=\+5 moved_vertices=(\d+) max_displacement_mm=(\d+\.\d+)", start)
    assert abs(float(edited[2]) - 50) < 0.01, edited[0]
    if mesh:
        assert int(edited[1]) >= vertices // 2, edited[0]
        edited_frame = guest["wait"](maximized_frame_pattern, start)
        assert int(edited_frame[2]) >= triangles, edited_frame[0]
        edited_view = capture_mesh_view(qmp, "edited", lambda view: view["top"] <= neutral_view["top"] - 5)
    else:
        assert int(edited[1]) == 8, edited[0]
        time.sleep(0.5)
        qmp.cmd("screendump", {"filename": str(out / "edited.ppm")})
    start = guest["size"]()
    qmp.key("down")
    reset = guest["wait"](r"\[persona.silk.edit\] height_cm=\+0 moved_vertices=0 max_displacement_mm=0\.000", start)
    if mesh:
        reset_frame = guest["wait"](maximized_frame_pattern, start)
        assert int(reset_frame[2]) >= triangles, reset_frame[0]
        capture_mesh_view(qmp, "reset", lambda view: view["pixels"] == neutral_view["pixels"])
        start = guest["size"]()
        qmp.key("right")
        guest["wait"](r"\[persona.silk.view\] profile", start)
        profile_frame = guest["wait"](maximized_frame_pattern, start)
        assert int(profile_frame[2]) >= triangles, profile_frame[0]
        capture_mesh_view(qmp, "profile", lambda view: view["width"] < neutral_view["width"] / 2)
    start = guest["size"]()
    qmp.key("f11")
    closed = guest["wait"](rf"\[egui.closed\] target={ready[1]} task={ready[2]} frames=(\d+)", start)
    receipt = {"passed": True, "nic": "none", "app_target": int(ready[1]), "task": int(ready[2]),
               "edited": edited[0], "reset": reset[0], "close": closed[0]}
    if mesh:
        receipt["mesh"] = {"vertices": vertices, "triangles": triangles,
                           "front_ms": int(front_frame[3]), "edit_ms": int(edited_frame[3]),
                           "reset_ms": int(reset_frame[3]), "profile_ms": int(profile_frame[3])}
        receipt["screen_reset_matches_neutral"] = True
        receipt["screen_head_moved_px"] = neutral_view["top"] - edited_view["top"]
        receipt["capture_sha256"] = {path.stem: hashlib.sha256(path.read_bytes()).hexdigest()
                                     for path in sorted(out.glob("*.ppm"))}
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))
finally:
    guest["stop"]()
