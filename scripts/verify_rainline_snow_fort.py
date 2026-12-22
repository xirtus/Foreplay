#!/usr/bin/env python3
"""Verify the shared Rainline snow fort across independent player processes."""

import argparse
import json
import math
from pathlib import Path
import struct
import subprocess
import zlib

from verify_rainline_contact_play import check_png, load, require


PHASES = ("record", "reopen")
ROAD_STATIONS = 144
MIN_RUT_CUT_M = 0.11
MIN_EXIT_STATION_M = 8.7
MASS_TOLERANCE_KG = 0.001
WORLD_MASS_TOLERANCE_KG = 0.035
SAVE_HEADER = struct.Struct("<8sIQII")


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def saved_payload(slot, generation):
    require(type(generation) is int and generation > 0, "invalid save generation")
    suffix = "a" if generation % 2 else "b"
    path = slot / f"shared-snow.{suffix}"
    data = path.read_bytes()
    require(len(data) >= SAVE_HEADER.size, f"{path} has a truncated save envelope")
    magic, version, revision, size, checksum = SAVE_HEADER.unpack_from(data)
    payload = data[SAVE_HEADER.size:]
    require(
        (magic, version, revision, size) == (b"FPSLOT\0\0", 1, generation, len(payload)),
        f"{path} has the wrong SaveSlot envelope or generation",
    )
    require(
        zlib.crc32(payload, zlib.crc32(data[:24])) == checksum,
        f"{path} failed its save CRC",
    )
    saved = json.loads(payload)
    require(
        saved["version"] == 1 and all(
            isinstance(saved["state"].get(key), dict)
            for key in ("truck", "tools", "snowman", "player")
        ),
        "the save is missing the truck, tool, snowman, or player state",
    )
    return payload


def snapshot_fingerprint(payload):
    fingerprint = 0xCBF29CE484222325
    for byte in payload:
        fingerprint = ((fingerprint ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{fingerprint:016x}"


def verify_walls(walls):
    require(isinstance(walls, list) and len(walls) >= 3, "the fort needs at least three wall sections")
    centers = []
    for wall in walls:
        center = wall["center_xz_m"]
        rise = wall["rise_m"]
        require(
            isinstance(center, list) and len(center) == 2 and all(map(finite, center))
            and finite(rise) and rise > 0.1,
            "each fort wall needs a finite center and measurable rise",
        )
        centers.append(tuple(center))
    require(len(set(centers)) == len(centers), "the fort receipt counted a wall section twice")


def verify(evidence, slot, capture=False, observed_pids=None):
    record, reopen = (load(evidence, f"{phase}.json") for phase in PHASES)
    pids = (record["process_id"], reopen["process_id"])
    require(
        (record["phase"], reopen["phase"]) == PHASES
        and all(type(pid) is int and pid > 0 for pid in pids)
        and pids[0] != pids[1]
        and (observed_pids is None or pids == tuple(observed_pids)),
        "the receipts must come from separate record and reopen player processes",
    )
    payload = saved_payload(slot, record["generation"])
    fingerprint = snapshot_fingerprint(payload)
    for phase, receipt in zip(PHASES, (record, reopen), strict=True):
        require(
            receipt["generation"] == record["generation"]
            and receipt["snapshot_fingerprint"] == fingerprint
            and receipt["snapshot_bytes"] == len(payload)
            and receipt["saved_state_exact"] is True,
            f"{phase} did not match the snow state in the saved generation",
        )
        require(
            receipt["road_stations"] == ROAD_STATIONS and receipt["road_support_exact"] is True,
            f"{phase} changed protected road support",
        )
        require(
            finite(receipt["residual_kg"]) and abs(receipt["residual_kg"]) <= WORLD_MASS_TOLERANCE_KG,
            f"{phase} exceeded the shared snow mass tolerance",
        )

    for key in ("average_rut_cut_m", "truck_exit_station_m", "snowman_pieces", "snowman_kg", "fort_walls"):
        require(record[key] == reopen[key], f"the reopened {key} differs from the saved result")
    require(
        finite(record["average_rut_cut_m"]) and record["average_rut_cut_m"] >= MIN_RUT_CUT_M
        and finite(record["truck_exit_station_m"]) and record["truck_exit_station_m"] >= MIN_EXIT_STATION_M,
        "the K10 did not drive through the drift and cut measurable ruts",
    )
    require(
        record["snowman_pieces"] == 3 and finite(record["snowman_kg"]) and record["snowman_kg"] > 0,
        "the save did not retain a completed three-piece snowman",
    )
    verify_walls(record["fort_walls"])
    require(
        type(reopen["reopened_boot_contacts"]) is int and reopen["reopened_boot_contacts"] > 0
        and reopen["reopened_rut_tracks_exact"] is True,
        "Andreas recorded no boot contact in the exact saved K10 ruts",
    )
    before, after = reopen["wall_before_m"], reopen["wall_after_m"]
    require(
        all(map(finite, (before, after))) and before > after >= 0
        and reopen["fort_after_dig_persists"] is True,
        "digging left no persistent cut in the reopened wall",
    )
    masses = [reopen[key] for key in ("dug_kg", "carry_gain_kg", "field_loss_kg")]
    require(
        all(finite(mass) and mass > 0 for mass in masses)
        and max(masses) - min(masses) <= MASS_TOLERANCE_KG,
        "the reopened wall's field loss did not reach Andreas's inventory",
    )
    totals = (record["total_mass_kg"], reopen["total_mass_kg"])
    require(
        all(finite(total) and total > 0 for total in totals)
        and abs(totals[0] - totals[1]) <= WORLD_MASS_TOLERANCE_KG,
        "cold reopen and digging changed the accounted snow mass",
    )

    sizes = []
    if capture:
        for phase in PHASES:
            frames = sorted((evidence / f"{phase}-frames").glob("*.png"))
            require(len(frames) >= 2, f"{phase} is missing native motion frames")
            sizes.extend(tuple(check_png(frame)) for frame in frames)
        require(len(set(sizes)) == 1, "the native motion frames use different resolutions")
    print(
        f"Rainline processes {pids[0]} and {pids[1]} passed. "
        f"Generation {record['generation']} matched {len(payload):,} saved bytes. "
        f"{reopen['reopened_boot_contacts']} rut boot contacts and {masses[0]:.3f} kg dug. "
        f"{ROAD_STATIONS} protected road stations held. "
        f"{len(sizes)} native frames verified."
    )


def run(player, output, capture):
    output.mkdir()
    slot = output / "player-slot"
    action = "--capture-snow-fort" if capture else "--verify-snow-fort"
    observed_pids = []
    for phase in PHASES:
        log_path = output / f"{phase}.log"
        with log_path.open("w") as log, subprocess.Popen(
            [str(player), action, phase, str(output), str(slot)],
            stdout=log,
            stderr=subprocess.STDOUT,
        ) as process:
            observed_pids.append(process.pid)
            try:
                status = process.wait(timeout=480)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise ValueError(f"Rainline {phase} timed out. See {log_path}.") from None
            require(status == 0, f"Rainline {phase} exited with status {status}. See {log_path}.")
        if phase == "record":
            generation = load(output, "record.json")["generation"]
            recorded_bytes = saved_payload(slot, generation)
    require(saved_payload(slot, generation) == recorded_bytes, "reopen rewrote the recorded save generation")
    verify(output, slot, capture=capture, observed_pids=observed_pids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, metavar="PATH")
    parser.add_argument("--verify-only", action="store_true", help="Check an existing evidence directory")
    parser.add_argument("--save-dir", type=Path, help="Save directory for existing evidence, defaulting to PATH/player-slot")
    parser.add_argument("--capture", action="store_true", help="Require native motion frames")
    args = parser.parse_args()
    if args.verify_only:
        if len(args.paths) != 1:
            parser.error("provide EVIDENCE_DIR with --verify-only")
        evidence = args.paths[0]
        verify(evidence, args.save_dir or evidence / "player-slot", capture=args.capture)
    else:
        if len(args.paths) != 2 or args.save_dir is not None:
            parser.error("provide PLAYER NEW_OUTPUT_DIR for a fresh run")
        player, output = args.paths
        run(player.resolve(strict=True), output.resolve(), args.capture)


if __name__ == "__main__":
    main()
