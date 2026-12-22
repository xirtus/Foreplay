#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Replay the mounted project, every walk and its checkpoints on a real GPU.

--write establishes a local candidate after both presentation styles agree
on every state. --verify repeats both styles against the public receipt.
Optionally pass --source /path/to/GDS to compare the original animation
reader with the native one, pixel for pixel, in the same player and process
environment. Neither path is an Unreal executable or an Unreal reference.
No package paths, coordinates, images or game text go into the receipt.
"""

import argparse
import hashlib
import itertools
import json
import math
import os
import re
import struct
import subprocess
import tempfile
from pathlib import Path

from ue_hyper_world import BASE, atomic, check, data, digest

PORT = "hyper-gamedev-suite"
ARCHIVE = BASE / "port_mounts/port-archives" / PORT
PUBLIC = BASE / "docs/ports" / PORT
PLAYER = BASE / "crates/foreplay-player/src"
RECEIPT = PUBLIC / "playback.json"
EXTENSIONS = {"trail", "chime", "homestead", "escort", "starwheel", "guard", "gates", "palette"}
MENUS = {"menu", "wayfarer"}
REQUIRED = {
    "palette": {"palette-row", "palette-focus", "palette-gold", "palette-blue", "palette-finish"},
    "gates": {
        "gates-start",
        "gate-static",
        "gate-lift",
        "gate-clear",
        "gate-pass",
        "gate-reset",
        "gate-second",
        "gates-end",
    },
    "guard": {"guard-watch", "guard-hit", "guard-miss", "guard-return", "guard-clear"},
    "starwheel": {
        "starwheel",
        "starwheel-start",
        "starwheel-reset",
        "starwheel-align",
        "starwheel-next",
        "starwheel-solve",
        "starwheel-end",
    },
    "escort": {
        "escort-" + s
        for s in "start greet invite alongside wait resume return home".split()
    },
    "wayfarer": {
        "wayfarer",
        "wayfarer-walks",
        "journeys",
        "paths",
        "spells",
        "gale",
        "recharge",
        "locked",
        "restored",
        "renewed",
    },
    "trail": {
        "trail-" + s for s in "start hart board saddle stride turn leave park".split()
    },
    "chime": {
        "chime-" + s
        for s in "start courier listen resonate off-beat harmony release".split()
    },
    "homestead": {
        "homestead-" + s
        for s in "start coins farmer general fisher seed watered fed cutting cast bite settled landed willow harvest yield".split()
    },
    "menu": {
        "intro",
        "home",
        "walks",
        "walks-last",
        "walk-start",
        "arrival",
        "style-switched",
        "style-restored",
        "workshop",
        "inventory",
        "load",
        "secondary",
        "locomotion",
        "craft",
        "audio",
        "video",
        "map",
        "gestures",
    },
    "delivery": {
        "crafted",
        "inspect-rotated",
        "inspect-reset",
        "reward",
        "shipment",
        "completed",
    },
    "barter": {"cash", "offer", "refused", "order", "bought", "resale", "sold"},
    "landmarks": {
        "unknown",
        "mystery-map",
        "point-one",
        "point-two",
        "point-three",
        "places-map",
    },
    "workshop": {
        "fuel-flame",
        "smelt",
        "cut",
        "built",
        "stored",
        "protected",
        "withdrawn",
        "returned",
        "salvaged",
    },
    "builder": {
        "construction",
        "fiber",
        "bundle",
        "logs",
        "batch",
        "mount",
        "frame",
        "curve",
        "fence",
    },
    "carpentry": {"chair", "contact"},
    "expedition": {"shipment-paid", "vault", "swim", "equipped"},
    "field": {"rod", "meal", "milled"},
    "training": {"climb", "low-vault", "mantle", "ride", "summit"},
    "outfitter": {"hat", "pack", "ring", "necklace", "complete-outfit"},
    "scholar": {"learned", "unavailable", "reviewed"},
    "respawn": {"countdown", "arena"},
    "information": {
        "custom",
        "notice",
        "center",
        "left",
        "right",
        "top",
        "bottom",
        "top-right",
        "top-left",
        "bottom-left",
        "bottom-right",
    },
    "pickups": {"single", "fixed", "radius", "reappear", "relocated", "restocked"},
    "library": {"index", "reread"},
    "appearance": {"primary", "secondary", "reset"},
    "circuits": {"inverted", "restored", "open"},
    "conversation": {"listen", "choice", "answer", "depart"},
    "keyquest": {
        "old-court",
        "latch",
        "threshold",
        "locked",
        "key",
        "unlock",
        "doorway",
        "through",
    },
    "markers": {
        "mark",
        "pair",
        "clear",
        "done",
        "mark-map",
        "pair-map",
        "clear-map",
        "done-map",
    },
    "storage": {"supply", "withdraw", "held", "deposit", "divided", "short"},
    "foundry": {
        "fuel-flame",
        "fiber-roll",
        "charcoal",
        "iron-ore",
        "materials",
        "bench-plan",
        "workbench",
        "saw",
        "floorboards",
        "second-plan",
        "smelter",
        "pour",
        "ingot",
        "stocked",
    },
    "fitting": {"coat", "hood", "replace", "match", "backpack", "kit"},
    "swimming": {"deck", "submerge", "dive", "surface", "sprint", "ramp"},
    "gathering": {"stick", "sticks", "stone", "stones", "tinder", "recipe", "made"},
    "pantry": {
        "fuel-flame",
        "provisions",
        "sawing",
        "cooking",
        "pantry-plan",
        "carried",
        "preserved",
    },
    "roster": {
        "hall",
        "create-third",
        "create-fourth",
        "limit",
        "roster-one",
        "roster-two",
        "roster-three",
        "roster-four",
        "toggle",
        "balance",
        "waiting",
        "active",
        "team-point",
        "player-point",
        "deduction",
        "assist",
        "remove-point",
        "round-end",
    },
    "cinema": {
        "screening",
        "aerial",
        "stills",
        "uncut",
        "touchdown",
        "return-flight",
        "skip-ready",
        "skipped",
    },
    "guides": {
        "trailhead",
        "motion-keys",
        "quiet",
        "guide-welcome",
        "marathon",
        "health",
        "points",
        "shared",
        "mushroom",
        "mushroom-picked",
        "safe-keeping",
        "locker",
        "locked-note",
        "sealed",
        "preview-closed",
        "preview-motion",
        "preview-open",
        "preview-return",
        "pose-first",
        "pose-last",
        "pose-rewind",
    },
    "queue": {
        "work-orders",
        "six-orders",
        "one-cancelled",
        "clear-prompt",
        "first-batch",
        "wall-ready",
        "wall-made",
    },
    "perspective": {
        "body-view",
        "body-return",
        "lens-yard",
        "right-shoulder",
        "left-shoulder",
        "look-back",
        "view-toggle",
        "eye-level",
        "low-view",
        "third-person",
        "clearance",
    },
    "footsteps": {
        "sound-yard",
        "wet-grass",
        "dry-grass",
        "stone-path",
        "snowfall",
        "boards",
        "shallows",
        "dune",
        "felt",
        "stream",
    },
    "distance": {
        "outside-zone",
        "inside-zone",
        "half-turn",
        "combined-range",
        "leaving-range",
        "empty-zone",
    },
    "survey": {
        "survey-point",
        "signal-start",
        "signal-wheel",
        "tracking",
        "moving-pack",
        "expired",
        "mark-wall",
        "wall-mark",
        "signal-end",
        "moving-chart",
    },
    "loading": {
        "foyer",
        "approach",
        "overview",
        "styles",
        "film",
        "second-tip",
        "visitor",
        "visit-jump",
        "minimal",
        "artwork",
        "prism",
        "turntable",
    },
    "village": {"hamlet", "village", "ruins", "intact", "hello", "unload"},
    "outline": {
        "colour-stands",
        "gallery",
        "amber",
        "scarlet",
        "indigo",
        "through-wall",
        "screened",
        "symbols",
        "wall-lit",
        "wall-hidden",
        "gallery-sprites",
    },
    "network": {"plinth", "one-cube", "three-cubes", "five-cubes", "no-cubes"},
    "clock": {
        "clock-room",
        "start-clock",
        "time-limit",
        "pause-clock",
        "restart-clock",
        "unlimited",
        "stop-clock",
    },
    "shortcuts": {
        "berry-stall",
        "contents",
        "redberry",
        "object-card",
        "berry-turned",
        "berry-reset",
        "pinned",
        "eight",
        "used",
        "last-berry",
        "all-eaten",
        "empty-slot",
    },
    "portals": {
        "portals-start",
        "cave-gate",
        "cave-request",
        "stay",
        "cave-confirm",
        "cave-arrival",
        "cave-before",
        "cave-color",
        "cave-log",
        "cave-return",
        "cave-leave",
        "cave-home",
        "partition-gate",
        "partition-confirm",
        "partition-arrival",
        "partition-before",
        "partition-color",
        "partition-return",
        "partition-leave",
        "partition-home",
    },
    "sliding": {
        "slope-rail",
        "slope-approach",
        "run-up",
        "slide-entry",
        "sliding",
        "low-speed",
        "upright",
        "slide-exit",
    },
    "replication": {
        "gesture-one",
        "gesture-two",
        "carried-cube",
        "replica-montage",
        "replica-animation",
        "replica-sound",
        "cube-on",
        "cube-off",
    },
    "production": {
        "stock-supplies",
        "stock-workshop",
        "stock-reserved",
        "stock-refunded",
        "stock-first-run",
        "stock-second-run",
        "stock-wall",
        "stock-finished",
        "stock-withdrawn",
    },
    "catch": {
        "catch-edge",
        "catch-released",
        "catch-miss",
        "catch-hold",
        "catch-grip",
        "catch-pull",
        "catch-top",
    },
    "roll": {
        "roll-lane",
        "roll-first",
        "roll-launch",
        "roll-spin",
        "roll-land",
        "roll-side",
        "roll-done",
    },
    "infirmary": {
        "care-supplies",
        "care-poison",
        "care-pulse",
        "care-antidote",
        "care-bleeding",
        "care-recovered",
        "care-wound",
        "care-bandage",
        "care-infection",
        "care-healthy",
    },
    "pack": {
        "pack-coins",
        "pack-tanner",
        "pack-equipped",
        "pack-general",
        "pack-fisher",
        "pack-woodcutter",
        "pack-open",
        "pack-timber",
        "pack-packed",
        "pack-guarded",
        "pack-take",
        "pack-returned",
        "pack-stowed",
    },
    "precache": {
        "warm-primer",
        "warm-prepare",
        "warm-present",
        "warm-continue",
        "warm-prepared",
    },
    "pooling": {
        "pool-shimmer",
        "pool-clock",
        "pool-overflow",
        "pool-release",
        "pool-rest",
        "pool-idle",
    },
    "focus": {"approach-guide", "focus-guide", "hold-guide", "clear-guide"},
    "residents": {
        "residents-start",
        "residents-observe",
        "residents-noticed",
        "residents-retreat",
        "residents-wander",
        "residents-notice",
        "residents-follow",
        "residents-rest",
    },
    "affiliation": {
        "affiliation-start",
        "affiliation-join-order",
        "affiliation-different",
        "affiliation-order-query",
        "affiliation-chaos-query",
        "affiliation-neutral",
        "affiliation-join-chaos",
        "affiliation-both",
        "affiliation-leave-chaos",
        "affiliation-leave-order",
        "affiliation-unaffiliated",
    },
    "memory": {
        "memory-start",
        "memory-unseen",
        "memory-remember",
        "memory-recall",
        "memory-rise",
        "memory-above",
        "memory-return",
        "memory-forget",
        "memory-still",
    },
    "counters": {
        "counters-start",
        "counters-west",
        "counters-north",
        "counters-east",
        "counters-south",
        "counters-empty",
    },
    "readout": {
        "readout-start",
        "readout-before",
        "readout-active",
        "readout-nearby",
        "readout-outside",
        "readout-cleared",
    },
    "doe": {"doe-start", "doe-standing", "doe-blend", "doe-rest", "doe-reset"},
    "larder": {
        "larder-start",
        "larder-small",
        "larder-medium",
        "larder-large",
        "larder-supply",
        "larder-return",
        "larder-dynamic",
        "larder-fresh",
        "larder-slow",
        "larder-bin",
        "larder-kept",
    },
    "salvage": {
        "salvage-start",
        "salvage-low",
        "salvage-common",
        "salvage-medium",
        "salvage-second",
        "salvage-high",
        "salvage-coins",
        "salvage-market",
        "salvage-paid",
    },
    "yard": {
        "yard-start",
        "yard-fuel",
        "yard-ore",
        "yard-timber",
        "yard-furnace",
        "yard-ingot",
        "yard-mill",
        "yard-planks",
    },
    "relay": {"relay-start", "relay-evening", "relay-daylight", "relay-repeat"},
    "hints": {
        "hints-start",
        "hints-exit",
        "hints-expired",
        "hints-reentry",
        "hints-cleared",
        "hints-binding",
    },
    "bubbles": {
        "bubbles-start",
        "bubbles-nearby",
        "bubbles-bubble",
        "bubbles-overview",
        "bubbles-details",
        "bubbles-media",
        "bubbles-caption",
        "bubbles-example",
    },
    "world": {
        "world-start",
        "world-greeting",
        "world-discover",
        "world-outside",
        "world-rediscover",
    },
    "loadout": {
        "loadout-start",
        "loadout-coins",
        "loadout-tanner",
        "loadout-farmer",
        "loadout-fisher",
        "loadout-garden",
        "loadout-inlet",
        "loadout-recall",
        "loadout-clear",
    },
    "market": {"finish", "journal-full"},
    "wardrobe": {"outfit"},
    "progression": {"spent", "skills"},
}


def walks():
    flags = re.findall(
        r'"--([a-z]+)"\s*=>\s*Self::(\w+)', (PLAYER / "hyper_tour.rs").read_text()
    )
    menu = re.findall(
        r"\bwalk:\s*Walk::(\w+)", (PLAYER / "hyper_walk_menu.rs").read_text()
    )
    lookup = {v: k for k, v in flags}
    check(
        len(lookup) == len(flags) == len(set(menu)) == len(menu)
        and set(menu) == set(lookup),
        "Walk menu and CLI diverged",
    )
    names = ["menu", "wayfarer"] + [lookup[key] for key in menu]
    check(
        len(set(names)) == len(names) and set(names) == set(REQUIRED),
        "Register exactly one verifier for each walk",
    )
    return names


def png_hash(file):
    with file.open("rb") as f:
        check(
            f.read(16) == b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR", "Missing PNG header"
        )
        check(f.read(8) == struct.pack(">II", 1280, 720), "Unexpected render target")
        f.seek(-12, 2)
        check(f.read() == b"\x00\x00\x00\x00IEND\xaeB\x60\x82", "Incomplete PNG")
        f.seek(0)
        return hashlib.file_digest(f, "sha256").hexdigest()


def inspect(directory, name, style):
    gallery = json.loads((directory / "results.json").read_bytes())
    check(gallery["schema"] == "foreplay.hyper_gallery/1", "Unknown gallery format")
    frames = gallery["frames"]
    tags = [f["frame"] for f in frames]
    check(
        len(set(tags)) == len(tags) > 1
        and all(re.fullmatch(r"[a-z][a-z0-9-]*", n) for n in tags),
        f"{name}: repeated or malformed checkpoint",
    )
    check(
        set(tags) == {p.stem for p in directory.glob("*.png")},
        f"{name}: checkpoint/screenshot mismatch",
    )
    check(
        REQUIRED[name].issubset(tags),
        f"{name}: missing {sorted(REQUIRED[name] - set(tags))}",
    )
    if name not in MENUS:
        check(
            tags[-1] == "end"
            and frames[-1]["tick"] > 0
            and frames[-1]["tick"] % 4 == 0,
            f"{name}: no controlled handoff",
        )
        check(
            all(a["tick"] <= b["tick"] for a, b in itertools.pairwise(frames)),
            f"{name}: time reversal",
        )
    elif name == "menu":
        check(
            sum(tag.startswith("sky-") for tag in tags) == 14,
            "Climate coverage changed",
        )
    pixels = {}
    state = []
    for frame in frames:
        tag = frame["frame"]
        at = f"{name}/{tag}"
        check(
            type(frame["tick"]) is int
            and frame["tick"] >= 0
            and len(frame["position"]) == 3
            and all(map(math.isfinite, frame["position"])),
            f"{at}: invalid position or time",
        )
        check(
            all(
                re.fullmatch("[a-f0-9]{16}", frame[k]) for k in ("digest", "pixel_hash")
            ),
            f"{at}: malformed digest",
        )
        check(
            frame["golden"] is ((style == "golden") != (tag == "style-switched")),
            f"{at}: wrong style",
        )
        check(
            frame["loaded"] > 0
            and frame["loaded"] + frame["missing"] == frame["instances"]
            and (
                name == "portals"
                or frame["instances"] == gallery["counts"]["instances"]
            ),
            f"{at}: missing accounting",
        )
        pixels[tag] = (frame["pixel_hash"], png_hash(directory / (tag + ".png")))
        state.append(
            [
                tag,
                frame["tick"],
                frame["digest"],
                frame["secondary"],
                frame["position"],
                frame["status"],
            ]
        )
    if name == "menu":
        check(pixels["arrival"] != pixels["style-switched"], "Style change invisible")
        check(
            pixels["arrival"] == pixels["style-restored"],
            "Style round trip changed pixels",
        )
    if name in {"foundry", "workshop", "pantry"}:
        station = {"foundry": "pour", "workshop": "smelt", "pantry": "cooking"}[name]
        check(pixels["fuel-flame"] != pixels[station], "Station HUD did not hide")
        check(
            len({tuple(s[1:3]) for s in state if s[0] in {station, "fuel-flame"}}) == 1,
            "Hiding station HUD changed fuel",
        )
    if name == "replication":
        check(
            len({pixels[s] for s in ("cube-on", "carried-cube", "cube-off")}) == 3,
            "No change carrying the attached cube",
        )
    if name == "portals":
        by_name = {f["frame"]: f for f in frames}
        home = by_name["portals-start"]["map"]
        check(home == by_name["end"]["map"] == 9446, "Return to the wrong world")
        check(
            len(
                {
                    (by_name[k]["scene_tick"], by_name[k]["digest"])
                    for k in ["cave-gate", "cave-request", "stay"]
                }
            )
            == 1,
            "Canceled transfer changed inventory or time",
        )
        for prefix, level in [("cave", 8872), ("partition", 8873)]:
            for k in ["arrival", "before", "color", "return", "leave"]:
                check(by_name[f"{prefix}-{k}"]["map"] == level, "Wrong away map")
            check(by_name[prefix + "-home"]["map"] == home, "Missing home arrival")
            check(
                by_name[prefix + "-home"]["scene_tick"]
                == by_name[prefix + "-confirm"]["scene_tick"],
                "Home time advanced on visit",
            )
            check(
                pixels[prefix + "-before"] != pixels[prefix + "-color"],
                "No visible change at block",
            )
    if name == "shortcuts":
        check(
            pixels["object-card"] == pixels["berry-reset"] != pixels["berry-turned"],
            "Inventory model reset",
        )
        check(
            len(
                {
                    tuple(f[1:3])
                    for f in state
                    if f[0]
                    in {"object-card", "berry-turned", "berry-reset", "redberry"}
                }
            )
            == 1,
            "Item viewer advanced play",
        )
    if name == "loading":
        preview = {
            "styles",
            "film",
            "second-tip",
            "visitor",
            "visit-jump",
            "minimal",
            "artwork",
            "prism",
            "turntable",
            "end",
        }
        check(
            len({tuple(f[1:3]) for f in state if f[0] in preview}) == 1,
            "Preview changed the campaign",
        )
        check(
            len({pixels[f] for f in preview}) == len(preview),
            "Missing loading presentation",
        )
    if name == "outline":
        check(
            pixels["wall-lit"] != pixels["wall-hidden"],
            "Wall does not hide outlined objects",
        )
    if name == "survey":
        check(pixels["moving-pack"] != pixels["moving-chart"], "No signal on chart")
    if name == "guides":
        check(
            pixels["sealed"] == pixels["preview-return"],
            "Chest inspection did not restore the view",
        )
        check(
            pixels["pose-first"] != pixels["pose-last"], "Opening pose did not animate"
        )
        check(
            pixels["pose-first"] == pixels["pose-rewind"], "Opening pose did not rewind"
        )
        check(
            len(
                {
                    tuple(f[1:3])
                    for f in state
                    if f[0] in {"sealed", "preview-return"}
                    or f[0].startswith(("pose-", "preview-"))
                }
            )
            == 1,
            "Preview advanced simulation",
        )
    return state, pixels, gallery["counts"]


def one(player, name, style, root):
    env = os.environ.copy()
    for var in ("FOREPLAY_HYPER_ROOT", "FOREPLAY_HYPER_ARCHIVE"):
        env.pop(var, None)
    with tempfile.TemporaryDirectory(prefix="fp-walk-") as work:
        out = Path(work) / "gallery"
        command = [
            player,
            "--hyper",
            "--mount",
            ARCHIVE,
            "--hyper-source",
            root,
            "--style",
            style,
            "--gallery",
            out,
        ]
        if name in EXTENSIONS or name == "wayfarer":
            command.append("--wayfarer")
        if name not in MENUS:
            command.append("--" + name)
        result = subprocess.run(
            command,
            cwd=work,
            check=False,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=300,
        )
        check(
            result.returncode == 0,
            f"{name}/{style}: player exited {result.returncode}\n"
            + result.stdout[-1152:].decode(errors="replace"),
        )
        return inspect(out, name, style)


def compare(a, b, which):
    check(a[2] == b[2] and len(a[0]) == len(b[0]), f"{which}: changed counts")
    for fa, fb in zip(a[0], b[0], strict=True):
        check(fa == fb, f"{which}: different state at {fa[0]}")
    if which.endswith("source"):
        for tag, pair in a[1].items():
            check(pair == b[1][tag], f"{which}: changed pixels at {tag}")
    else:
        check(
            any(pair != b[1][tag] for tag, pair in a[1].items()),
            f"{which}: no rendered style difference",
        )


def verify(player, source):
    native = ARCHIVE / "motion/native"
    receipt = json.loads((PUBLIC / "motion-native.json").read_bytes())
    manifest = native / "manifest.json"
    check(
        not native.is_symlink()
        and not manifest.is_symlink()
        and digest(manifest.read_bytes()) == receipt["manifest_sha256"],
        "Native binding mismatch",
    )
    check(player.is_file(), "Pass --player with a release foreplay-player")
    binary = digest(player.read_bytes())
    entries = {}
    showcase = None
    for name in walks():
        golden = one(player, name, "golden", native)
        project = one(player, name, "project", native)
        compare(golden, project, name + "/styles")
        if source:
            raw = one(player, name, "golden", source)
            compare(golden, raw, name + "/source")
        if name == "menu":
            showcase = golden[2]
        rows = golden[0]
        entries[name] = {
            "mode": "wayfarer"
            if name in EXTENSIONS or name == "wayfarer"
            else "showcase",
            "checkpoints": [
                {"frame": r[0], "tick": r[1], "digest": r[2]} for r in rows
            ],
            "state_sha256": digest(data(rows)),
            **({"counts": golden[2]} if golden[2] != showcase else {}),
        }
        print(
            f"{name:14}  {len(rows):3} checkpoints   {rows[-1][1]:6} ticks   {rows[-1][2]}",
            flush=True,
        )
    check(
        binary == digest(player.read_bytes()), "Player was rebuilt during verification"
    )
    check(
        receipt["manifest_sha256"] == digest(manifest.read_bytes()),
        "Native motion bank changed during verification",
    )
    return {
        "schema": "foreplay.hyper_playback/1",
        "native_manifest": receipt["manifest_sha256"],
        "styles": ["golden", "project"],
        "counts": showcase,
        "walks": len(entries) - len(MENUS),
        "showcase_walks": len(entries) - len(MENUS) - len(EXTENSIONS),
        "wayfarer_walks": len(EXTENSIONS),
        "checkpoints": sum(len(row["checkpoints"]) for row in entries.values()),
        "ticks": sum(
            row["checkpoints"][-1]["tick"]
            for k, row in entries.items()
            if k not in MENUS
        ),
        "runs": entries,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--player",
        type=Path,
        default=Path(os.environ.get("CARGO_TARGET_DIR", BASE / "target"))
        / "release/foreplay-player",
    )
    ap.add_argument(
        "--source",
        type=Path,
        help="optional original project for source/native pixel comparison",
    )
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    result = verify(
        args.player.resolve(), args.source.resolve() if args.source else None
    )
    if args.write:
        atomic(RECEIPT, (json.dumps(result, indent=2, sort_keys=True) + "\n").encode())
    check(json.loads(RECEIPT.read_bytes()) == result, "Playback differs from receipt")
    print(
        result["walks"],
        "walks,",
        result["ticks"],
        "ticks,",
        result["checkpoints"],
        "checkpoints per style. Original reader compared:",
        bool(args.source),
    )
