#!/usr/bin/env python3
"""Verify native Rainline footprints, slides, water, and a player-slot restart."""

import argparse
import json
from pathlib import Path
import struct
import subprocess
import zlib

from verify_rainline_contact_play import check_png, load, require


MATERIALS = ("snow", "sand", "mud")


def saved_generation(path, revision):
    data = path.read_bytes()
    magic, version, found_revision, payload_len, crc = struct.unpack_from("<8sIQII", data)
    require(magic == b"FPSLOT\0\0" and version == 1, f"{path} has no player save envelope")
    require(found_revision == revision and payload_len == len(data) - 28, f"{path} has the wrong generation")
    require(zlib.crc32(data[28:], zlib.crc32(data[:24])) == crc, f"{path} failed its save CRC")
    payload = json.loads(data[28:])
    require(payload["version"] == 1 and not payload["state"]["in_vehicle"], f"{path} is not an on-foot save")
    return payload["state"]


def unpack_foot_trail(packed):
    cells = []
    for support, grid, channels, water in packed["cells"]:
        key = {
            "support_id": support,
            "tile_xz": [coordinate // 32 for coordinate in grid],
            "local_xz": [coordinate % 32 for coordinate in grid],
        }
        sample = dict(zip(("depth", "rim", "compaction", "shear", "pigment"), channels, strict=True))
        cells.append([key, {**sample, "water": water}])
    return {**packed, "cells": cells}


def verify(output):
    evidence = output / "evidence"
    slot = output / "player-slot"
    quit_receipt = load(evidence, "foot-quit.json")
    resume = load(evidence, "foot-resume.json")
    saved = saved_generation(slot / "player.a", 1)
    saved_generation(slot / "player.b", 2)
    require(
        quit_receipt["process_id"] == resume["prior_process_id"]
        and quit_receipt["process_id"] != resume["process_id"],
        "the footage must use separate game processes",
    )
    require(
        unpack_foot_trail(saved["foot_trail"]) == load(evidence, "expected-foot-trail.json")
        and saved["neptune"] == load(evidence, "expected-foot-neptune.json")
        and resume["saved_player_position_error_m"] <= 0.002,
        "the player journal did not retain the terrain, water, and player position together",
    )
    require(
        quit_receipt["neptune_accepted_m3"] > 1e-7
        and quit_receipt["neptune_supplied_m3"] > 1e-7,
        "the foot surfaces did not exchange water with the local Neptune receivers",
    )
    weather = quit_receipt["weather_step"]
    surfaces = {item["material"]: item for item in weather["foot_surfaces"]}
    require(
        set(surfaces) == set(MATERIALS)
        and abs(weather["source_balance_error_m3"]) < 1e-6
        and abs(weather["receiver_balance_error_m3"]) < 1e-6
        and abs(weather["foot_exchange_balance_error_m3"]) < 1e-6
        and surfaces["snow"]["snowmelt_m3"] > 0
        and surfaces["sand"]["trail"]["infiltrated_m3"] > 0,
        "the final weather step did not conserve water or apply the surface-specific responses",
    )
    require(
        set(quit_receipt["materials"]) == set(MATERIALS),
        "all three deformable surfaces must have been crossed",
    )
    sizes = {}
    matching_images = {}
    for material in MATERIALS:
        surface = quit_receipt["materials"][material]
        require(surface["footfalls"] >= 4 and surface["slide_stamps"] >= 2, f"{material} did not get a real stride and slide")
        require(surface["slide_moving_distance_m"] >= 0.25, f"{material} slide did not move")
        require(
            surface["print_depth_m"] > 0.001
            and surface["rim_height_m"] > 0.0005
            and surface["slide_depth_m"] > 0.001
            and surface["tread_relief_m"] > 0.0005,
            f"{material} has no depth, rim, tread, or slide relief",
        )
        require(resume["matching_projection_texels"][material] == 65_536, f"{material} projected differently after reload")
        names = (
            f"{material}-tread.png",
            f"{material}-before-quit.png",
            f"{material}-after-reload.png",
        )
        for name in names:
            sizes[name] = check_png(evidence / name)
        matching_images[material] = (evidence / names[1]).read_bytes() == (evidence / names[2]).read_bytes()
    require(len({tuple(size) for size in sizes.values()}) == 1, "some captures used a different-size viewport")
    receipt = {
        "sizes_px": sizes,
        "identical_before_after_pngs": matching_images,
        "duration_ticks": quit_receipt["ticks"],
        "player_slot_generations": [1, 2],
    }
    (evidence / "foot-capture-check.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        f"Rainline foot processes {quit_receipt['process_id']} and {resume['process_id']} passed. "
        f"{len(sizes)} native captures. {quit_receipt['neptune_accepted_m3'] * 1000:.3f} L accepted by Neptune."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("player", type=Path, help="Path to the native Rainline executable")
    parser.add_argument("output", type=Path, help="A new directory for the isolated slot and evidence")
    args = parser.parse_args()
    player = args.player.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir()
    (output / "evidence").mkdir()
    for phase in ("record", "reload"):
        with (output / f"{phase}.log").open("w") as log:
            subprocess.run(
                [str(player), "--foot-play-review", phase, str(output / "evidence"), str(output / "player-slot")],
                check=True, stdout=log, stderr=subprocess.STDOUT, timeout=480,
            )
    verify(output)


if __name__ == "__main__":
    main()
