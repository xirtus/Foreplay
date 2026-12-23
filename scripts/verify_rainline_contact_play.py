#!/usr/bin/env python3
"""Run a windowed Rainline drive, quit, and reopen it in a separate process."""

import argparse
import json
import math
from pathlib import Path
import struct
import subprocess
import zlib


FRAMES = (
    "clean-terrace.png",
    "601-cuts-ruts.png",
    "rain-in-ruts.png",
    "601-leaves-terrace.png",
    "before-quit-ruts.png",
    "after-reload-ruts.png",
    "601-back-over-ruts.png",
)


def check_png(path):
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        raise ValueError(f"{path} has no PNG header")
    width, height = struct.unpack(">II", data[16:24])
    offset = 8
    end_found = False
    while offset + 12 <= len(data):
        size = struct.unpack_from(">I", data, offset)[0]
        chunk = data[offset + 4 : offset + 8 + size]
        expected = struct.unpack_from(">I", data, offset + 8 + size)[0]
        if zlib.crc32(chunk) != expected:
            raise ValueError(f"{path} is corrupt")
        offset += size + 12
        if chunk[:4] == b"IEND":
            end_found = True
            break
    if not end_found or offset != len(data) or width < 900 or height < 560:
        raise ValueError(f"{path} is incomplete or too small for review")
    return [width, height]


def load(directory, filename):
    return json.loads((directory / filename).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(evidence):
    quit_receipt = load(evidence, "quit.json")
    resume = load(evidence, "resume.json")
    returned = load(evidence, "return.json")
    drainage = quit_receipt["neptune_rain_step"]
    require(
        quit_receipt["process_id"] == resume["prior_process_id"]
        and resume["process_id"] == returned["process_id"]
        and resume["process_id"] != quit_receipt["process_id"],
        "the return must come from an independent Rainline process",
    )
    require(
        quit_receipt["distance_outside_focus_m"] > 0
        and quit_receipt["stored_cells"] == resume["restored_cells"]
        and quit_receipt["surface"] == resume["surface"]
        and resume["matching_projection_texels"] == 65_536,
        "the reopened slot did not preserve the trail after departure",
    )
    require(
        math.isfinite(resume["parked_position_error_m"])
        and resume["parked_position_error_m"] <= 0.002
        and resume["parked_rotation_error_rad"] <= 0.002,
        "the 601 did not resume at the quit pose",
    )
    require(
        drainage["accepted_to_date_m3"] > 1e-7
        and abs(drainage["source_balance_error_m3"]) < 1e-6
        and abs(drainage["receiver_balance_error_m3"]) < 1e-6,
        "the drive did not account for water delivered to Neptune",
    )
    require(
        returned["wet_loaded_contacts"] >= 24
        and 0 < returned["wet_contact_min_dynamic_mu"] < 1
        and 0 < returned["witness_grip_multiplier"] < 1,
        "the return did not measure loaded contacts and reduced grip in the wet trail",
    )
    sizes = {name: check_png(evidence / name) for name in FRAMES}
    require(
        len({tuple(size) for size in sizes.values()}) == 1,
        "the matched captures use different resolutions",
    )
    before = (evidence / "before-quit-ruts.png").read_bytes()
    after = (evidence / "after-reload-ruts.png").read_bytes()
    image_receipt = {
        "sizes_px": sizes,
        "before_and_after_reload_pngs_identical": before == after,
    }
    (evidence / "capture-check.json").write_text(json.dumps(image_receipt, indent=2) + "\n")
    print(
        f"Rainline processes {quit_receipt['process_id']} and {returned['process_id']} passed. "
        f"{returned['wet_loaded_contacts']} loaded wet contacts on return. "
        f"{drainage['accepted_to_date_m3'] * 1000:.3f} L accepted by Neptune. "
        f"{len(sizes)} native captures."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("player", type=Path, help="Path to the native Rainline executable")
    parser.add_argument("output", type=Path, help="A new directory for the isolated slot and evidence")
    options = parser.parse_args()
    player = options.player.resolve(strict=True)
    output = options.output.resolve()
    output.mkdir()
    evidence = output / "evidence"
    slot = output / "player-slot"
    evidence.mkdir()
    with (output / "record.log").open("w") as record:
        subprocess.run(
            [str(player), "--contact-play-review", "record", str(evidence), str(slot)],
            check=True, stdout=record, stderr=subprocess.STDOUT, timeout=480,
        )
    require(any(slot.iterdir()), "Rainline closed without writing a player save")
    with (output / "reload.log").open("w") as reload:
        subprocess.run(
            [str(player), "--contact-play-review", "reload", str(evidence), str(slot)],
            check=True, stdout=reload, stderr=subprocess.STDOUT, timeout=480,
        )
    verify(evidence)


if __name__ == "__main__":
    main()
