#!/usr/bin/env python3
"""Verify the archived Rainline granular mud and live ditch capture bundles."""

import argparse
from collections import defaultdict
from fractions import Fraction
import json
import math
from pathlib import Path
import struct
import subprocess
import sys


class EvidenceError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise EvidenceError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def within(value, tolerance, label):
    require(
        math.isfinite(value) and abs(value) <= tolerance,
        f"{label} {value:.9g} exceeds tolerance {tolerance:.9g}",
    )


def png_size(path, expected):
    with path.open("rb") as image:
        header = image.read(24)
    require(
        len(header) == 24
        and header[:16] == b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
        and struct.unpack(">II", header[16:]) == tuple(expected),
        f"{path} has the wrong PNG size or header",
    )


def same_native_position(left, right):
    # Checkpoint JSON writes shortest f32 decimals; the timeline widens them to f64.
    return len(left) == len(right) and all(
        struct.pack("f", a) == struct.pack("f", b) for a, b in zip(left, right)
    )


def probe_movie(path, fps, frames, size):
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-count_frames",
            "-show_entries",
            "stream=codec_name,codec_type,width,height,pix_fmt,r_frame_rate,"
            "duration,nb_frames,nb_read_frames,sample_rate,channels",
            "-of", "json", str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    require(not result.stderr.strip(), f"{path} decode error: {result.stderr.strip()}")
    streams = json.loads(result.stdout)["streams"]
    video = [stream for stream in streams if stream["codec_type"] == "video"]
    require(len(video) == 1, f"{path} must contain one video stream")
    video = video[0]
    require(
        int(video["nb_frames"]) == int(video["nb_read_frames"]) == frames
        and Fraction(video["r_frame_rate"]) == fps
        and (video["width"], video["height"]) == tuple(size),
        f"{path} frame count, rate or size disagrees with its receipt",
    )
    within(float(video["duration"]) - frames / fps, 1e-6, f"{path.name} duration")
    return video, [stream for stream in streams if stream["codec_type"] == "audio"]


def fingerprint_k10(path):
    # Mirrors foreplay_player::embedded_pack::fnv1a_64 for the model receipt.
    value = 0xCBF29CE484222325
    with path.open("rb") as source:
        while chunk := source.read(65536):
            for byte in chunk:
                value = ((value ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"


def verify_mud(directory, k10_asset):
    receipt = load(directory / "takes.json")
    survey = receipt["continuous_deep_run"]
    vehicle = receipt["vehicle"]
    require(
        receipt["backend"] == "Metal" and receipt["preview"] is False,
        "granular mud needs the native Metal capture receipt",
    )
    require(
        vehicle["vehicle"] == "1985 Chevrolet K10703"
        and fingerprint_k10(k10_asset) == vehicle["content_fingerprint"],
        "K10 mesh does not match the captured model fingerprint",
    )
    require(
        survey["shifted_to_low"] is False and survey["reverse_retries"] == 0,
        "granular mud evidence must describe one continuous 4H drive",
    )
    cuts, takes = survey["cuts"], receipt["takes"]
    cameras = ["deep_head_on", "driver_eye", "deep_climb", "runoff"]
    require(
        [take["camera"] for take in takes] == [cut["camera"] for cut in cuts] == cameras,
        "mud cuts and takes must describe the head-on, wiper, climb and crest in order",
    )
    first_movie_frame = 0
    next_sim_frame = cuts[0]["from"]
    for take, cut in zip(takes, cuts):
        require(
            cut["from"] == next_sim_frame
            and cut["from"] <= cut["still_at"] < cut["until"]
            and cut["until"] > cut["from"]
            and take["first_frame"] == first_movie_frame
            and take["frames"] == cut["until"] - cut["from"]
            and take["reference"] == cut["reference"]
            and take["still"] == f"{cut['reference']:02}-{cut['slug']}.png",
            f"mud timeline has an inconsistent {cut['camera']} cut or still",
        )
        png_size(directory / take["still"], (1600, 900))
        first_movie_frame += take["frames"]
        next_sim_frame = cut["until"]

    wiper, end = cuts[1], takes[-1]
    require(
        first_movie_frame == receipt["frames"]
        and wiper["from"] <= survey["wiper_frame"] < wiper["until"]
        and end["final_station_m"] == survey["final_station_m"]
        and end["start_hub_datum_y_m"] == survey["crest_chassis_m"]
        and takes[1]["wiper_sweeps"] > 0 and takes[1]["wiped_mud_units"] > 0
        and survey["crest_chassis_m"] > survey["lowest_chassis_m"],
        "mud receipts disagree about total frames, wiper sweep or crest",
    )

    terrain = receipt["terrain"]
    rain_spent = math.fsum(terrain[key] for key in (
        "infiltrated_m3", "evaporated_m3", "stored_road_m3",
        "queued_outfall_m3", "delivered_neptune_m3",
    ))
    # Match the three bounds in rainline/mud_trail.rs.
    within(terrain["rainfall_m3"] - rain_spent, 1e-7, "rainfall balance")
    within(terrain["delivered_neptune_m3"] - terrain["puddle_volume_m3"], 1e-5,
           "Neptune puddle balance")
    bog = terrain["bog"]
    within(bog["standing_water_m3"] - bog["standing_water_seed_m3"], 1e-4,
           "deep bog initial water balance")

    fps, frames = receipt["fps"], receipt["frames"]
    within(receipt["duration_s"] - frames / fps, 1e-9, "mud receipt duration")
    _, audio = probe_movie(directory / "rainline-mud-crawl.mp4", fps, frames, (1600, 900))
    require(
        len(audio) == 1 and int(audio[0]["sample_rate"]) == 48000
        and audio[0]["channels"] == 2,
        "mud movie is missing its 48 kHz stereo track",
    )
    return f"K10 granular mud, 4H capture only: {frames} frames at {fps} fps"


def verify_edit_frames(directory, timeline, phase_states, saved_tick):
    phases = list(phase_states)
    samples = defaultdict(set)
    by_phase = defaultdict(list)
    last_phase = -1
    last_tick = last_water_tick = -1
    for index, frame in enumerate(timeline["frames"]):
        phase = frame["phase"]
        order = phases.index(phase)
        require(
            frame["frame"] == index and order >= last_phase,
            f"{directory.name} frame {index} is out of sequence",
        )
        tick, water_tick = frame["tick"], frame["rendered_water_tick"]
        if phase == "reopened" and order != last_phase:
            # The post-save live frames advanced past the saved checkpoint.
            require(water_tick == saved_tick, "timeline did not reopen at the saved tick")
            last_tick = last_water_tick = saved_tick
        require(tick >= last_tick and water_tick >= last_water_tick,
                f"{directory.name} simulation or rendered water regressed at frame {index}")
        last_phase, last_tick, last_water_tick = order, tick, water_tick
        revision, support, receiver = phase_states[phase]
        require(
            frame["revision"] == revision and frame["support_destination_m"] == support,
            f"{directory.name} revision or bank support disagrees at frame {index}",
        )
        runoff = frame["runoff"]
        if runoff is not None:
            require(
                runoff["cell"] == receiver
                and math.isfinite(runoff["accepted_m3"]) and runoff["accepted_m3"] > 0,
                f"{directory.name} runoff disagrees with the active receiver at frame {index}",
            )
            samples[phase].add(water_tick)
        by_phase[phase].append(frame)
        png_size(directory / "frames" / f"frame-{index:04}.png", timeline["resolution"])
    return samples, by_phase


def verify_edit_movie(directory, timeline, movie, stream, expected_frames):
    native_frames = len(timeline["frames"])
    require(
        native_frames == expected_frames == len(list((directory / "frames").glob("frame-*.png"))),
        f"{directory.name} native frame inventory disagrees with timeline or encoding receipt",
    )
    # Both encoded edit movies add an 82-pixel diagnostic caption to the native image.
    width, height = timeline["resolution"]
    video, _ = probe_movie(directory / movie, timeline["fps"], native_frames, (width, height + 82))
    require(
        all(video.get(key) == expected for key, expected in stream.items()),
        f"{directory.name} encoded stream disagrees with the video receipt",
    )
    return native_frames


def verify_ditch(directory):
    metrics = load(directory / "verification.json")
    timeline = load(directory / "timeline.json")
    encoding = load(directory / "video-verification.json")
    project = load(directory / "rainline-project.json")
    require(timeline["metrics"] == metrics, "ditch timeline and verification metrics diverge")

    # Match the native live ditch replay gate in rainline/live_replay/ditch_motion.rs.
    within(metrics["road_balance_error_m3"], 1e-10, "ditch road balance")
    within(metrics["water_receiver_balance_error_m3"], 1e-7, "ditch receiver balance")
    within(metrics["water_volume_residual_m3"], 5e-4, "ditch water residual")
    before_support, moved_support = metrics["bank_support_m"]
    require(
        metrics["cold_recook_matches"] is True
        and metrics["road_live_max_delta_m"] == metrics["road_cold_max_delta_m"] == 0
        and metrics["protected_road_stations"] > 0
        and abs(moved_support - before_support) > 0.04
        and metrics["bed_changed_cells"] > 0 and metrics["water_changed_faces"] > 0
        and 0 < metrics["flora_changed"] <= metrics["flora_affected"] <= metrics["flora_total"],
        "ditch receipt lacks the matched cold recook or protected road/local edit evidence",
    )
    creek = project["creek"]
    old_cell, new_cell = metrics["old_cell"], metrics["new_cell"]
    require(
        project["revision"] == 1
        and same_native_position(project["ditch_receiver_xz_m"], metrics["destination_xz_m"])
        and creek["tick"] == metrics["saved_tick"]
        and old_cell != new_cell == metrics["reopened_receiver"]
        and metrics["first_reopened_runoff_m3"] > 0
        and encoding["cold_draw_indices"] == metrics["cold_draw_indices"]
        and len(metrics["cold_draw_indices"]) == 2
        and all(count > 0 for count in metrics["cold_draw_indices"]),
        "ditch saved checkpoint, receiver or cold draw indices disagree",
    )

    original = (0, before_support, old_cell)
    moved = (1, moved_support, new_cell)
    states = {
        "before": original, "cooking": original,
        "published": moved, "follow-through": moved, "saved": moved, "reopened": moved,
    }
    samples, by_phase = verify_edit_frames(directory, timeline, states, creek["tick"])
    published = by_phase["published"]
    require(
        len(published) == 1 and published[0]["runoff"] is not None
        and published[0]["rendered_water_tick"] == metrics["published_tick"]
        and published[0]["runoff"]["accepted_m3"] == metrics["published_runoff_m3"]
        and metrics["published_tick"] < metrics["follow_through_tick"] < creek["tick"],
        "ditch publication frame disagrees with its water receipt",
    )
    counts = encoding["rendered_runoff_samples_by_phase"]
    followed = sum(tick <= metrics["follow_through_tick"] for tick in samples["follow-through"])
    require(
        counts == {phase: len(samples[phase]) for phase in states}
        and len(samples["before"]) == metrics["before_rendered_runoff_ticks"] >= 2
        and followed == metrics["moved_rendered_runoff_ticks"] >= 2
        and len(samples["reopened"]) == metrics["cold_rendered_runoff_ticks"] >= 2
        and len(samples["saved"]) >= 2,
        "ditch rendered runoff sample counts disagree",
    )
    native_frames = verify_edit_movie(
        directory, timeline, "Rainline-Live-Ditch-Edit.mp4",
        encoding["encoded_stream"], encoding["native_frames"],
    )
    return (
        f"Live ditch: {native_frames} frames, receiver {old_cell} to {new_cell}, "
        f"{len(samples['reopened'])} reopened runoff ticks, protected road unchanged"
    )


def verify_bank(directory, ditch_directory):
    metrics = load(directory / "verification.json")
    timeline = load(directory / "timeline.json")
    encoding = load(directory / "video-verification.json")
    project = load(directory / "rainline-project.json")
    ditch_camera = load(ditch_directory / "timeline.json")["camera"]
    original, sculpted, moved = metrics["bank_support_m"]
    old_cell, new_cell = metrics["old_cell"], metrics["new_cell"]
    require(
        timeline["metrics"] == metrics and timeline["camera"] == ditch_camera
        and encoding["matches_previous_ditch_camera"] is True
        and project["revision"] == 2 and project["creek"]["tick"] == metrics["saved_tick"]
        and metrics["cold_recook_matches"] is True
        and metrics["road_max_delta_m"] == 0 and metrics["protected_road_stations"] > 0
        and original - sculpted >= 0.05 and metrics["unsculpted_curve_support_m"] - moved >= 0.05
        and old_cell != new_cell == metrics["reopened_cell"]
        and metrics["first_reopened_runoff_m3"] > 0
        and encoding["cold_draw_indices"] == metrics["cold_draw_indices"]
        and metrics["sculpt_bed_changed_cells"] > 0
        and metrics["sculpt_flora_changed"] > 0 and metrics["curve_flora_changed"] > 0,
        "bank camera, checkpoint, edit or cold recook receipts disagree",
    )
    recipe, saved_recipe = metrics["recipe"], project["bank_recipe"]
    sculpt, saved_sculpt = recipe["sculpt"], saved_recipe["sculpt"]
    require(
        recipe["version"] == saved_recipe["version"]
        and same_native_position(sculpt["center_xz_m"], saved_sculpt["center_xz_m"])
        and same_native_position(
            [sculpt["radius_m"], sculpt["depth_m"]],
            [saved_sculpt["radius_m"], saved_sculpt["depth_m"]],
        ),
        "bank checkpoint did not retain the authored sculpt",
    )
    pins = [pin for pin in recipe["pins"] if pin is not None]
    saved_pins = [pin for pin in saved_recipe["pins"] if pin is not None]
    roots = metrics["pinned_roots_after_curve_m"]
    require(
        len(pins) == len(saved_pins) == len(roots) > 0
        and metrics["pinned_roots_after_reopen_m"] == roots
        and all(
            pin["slot"] == saved_pin["slot"]
            and same_native_position(pin["root_xz_m"], saved_pin["root_xz_m"])
            and same_native_position(pin["root_xz_m"], [root[0], root[2]])
            for pin, saved_pin, root in zip(pins, saved_pins, roots)
        ),
        "bank checkpoint or cold recook did not retain the pinned roots",
    )
    before, bank, curve = (0, original, old_cell), (1, sculpted, old_cell), (2, moved, new_cell)
    states = {
        "before": before, "bank-cooking": before, "bank-published": bank, "bank-live": bank,
        "curve-published": curve, "recooked": curve, "saved": curve, "reopened": curve,
    }
    samples, by_phase = verify_edit_frames(directory, timeline, states, metrics["saved_tick"])
    publication = by_phase["curve-published"]
    require(
        {phase: len(ticks) for phase, ticks in samples.items()} == encoding["runoff_sample_counts"]
        and len(publication) == len(by_phase["bank-published"]) == 1
        and publication[0]["rendered_water_tick"] == metrics["curve_published_tick"]
        and publication[0]["runoff"]["accepted_m3"] == metrics["moved_accepted_m3"]
        and metrics["follow_through_tick"] in samples["recooked"]
        and len(samples["reopened"]) >= 2,
        "bank publication or rendered runoff sample counts disagree",
    )
    stream = encoding["stream"]
    native_frames = verify_edit_movie(
        directory, timeline, "Rainline-Editable-Bank.mp4", stream, int(stream["nb_frames"]),
    )
    return f"Editable bank: {native_frames} frames, {len(roots)} pinned roots and moved outlet retained"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mud-dir", type=Path, required=True, help="granular mud capture directory")
    parser.add_argument("--ditch-dir", type=Path, required=True, help="live ditch capture directory")
    parser.add_argument("--bank-dir", type=Path, help="optional editable bank capture directory")
    parser.add_argument(
        "--k10-asset",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "docs/design/k10-coach/K10.glb",
        help="asset corresponding to the archived K10 fingerprint",
    )
    args = parser.parse_args()
    try:
        results = [verify_mud(args.mud_dir, args.k10_asset), verify_ditch(args.ditch_dir)]
        if args.bank_dir is not None:
            results.append(verify_bank(args.bank_dir, args.ditch_dir))
    except subprocess.CalledProcessError as error:
        print(f"FAIL: ffprobe exited {error.returncode}: {error.stderr.strip()}", file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError, TypeError, IndexError, ZeroDivisionError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    for result in results:
        print(f"PASS: {result}")
    print("Scope: archived capture and receipt checks. The native recook was reported by the receipt.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
