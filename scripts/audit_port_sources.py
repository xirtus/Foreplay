#!/usr/bin/env python3
"""Read-only source triage. Use --refresh NAME for a new aggregate snapshot."""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
from pathlib import Path

PORTS = Path(__file__).resolve().parents[1] / "docs/ports"
OUTPUT = PORTS / "rewrite-source-audit"
EPIC = "Library/Application Support/com.epicgames.eglv2"
UE = "Documents/Unreal Projects"
NAR = "Projects/j3games/narayana3js/staging/ue/NarExport/Content"
SHARED = "myproject-ocean-and-plugins/deep_uasset_scrape.json"
# Public product prefix, stable display name, project-relative install, scrape,
# restoration tier (0 = check current files first). Never use free-form manifest
# text as a display name, output path, glob, or additional search root.
TARGETS = [
    ("4898e707", "City Sample", "CitySample", "city-sample", 0),
    ("d79688f5", "Electric Dreams Env", "ElectricDreamsEnv", "electric-dreams-env", 0),
    ("196c70cd", "Fluid Flux", "@FluidFlux", "fluid-flux", 0),
    ("6c97ce58", "Hyper GameDev Suite Core", "HyperGameDevSuiteCoreGDSC", "hyper-gamedev-suite", 1),
    ("9a175ace", "Moore’s RPG Template", "MooreSRPGTemplate", "moores-rpg", 1),
    ("b3e6e357", "Voyager", "VoyagerThirdPersonShooter", "voyager-fps", 1),
    ("93faede1", "Lyra", "LyraStarterGame", "lyra-starter-game", 1),
    ("ef04a196", "Action RPG", "ActionRPG", "action-rpg-ue4", 1),
    ("9a9f66b4", "GOAP NPC", "ActionRPG/Plugins/GOAP", None, 1),
    ("d00ce006", "Ultimate Character", "UltimateCharacter", "ultimate-character", 1),
    ("081a1b36", "River Generator – PCG Biome", "RiverGeneratorPCGBiome", "wave12-crowds-and-ezriver/ezriver_pcg_biome_deep_scrape.json", 1),
    ("2909157b", "City Sample Vehicles", "+CitySampleVehicles", SHARED, 2),
    ("903037e9", "City Sample Crowds", "+CitySampleCrowd", "wave12-crowds-and-ezriver/city_sample_crowds_deep_scrape.json", 2),
    ("dc86686f", "jRPG Template", "JRPGTemplate", "citysample-and-jrpg/jrpg_deep_uasset_scrape.json", 2),
    ("c5ed8d3f", "Modern RPG Bundle", "ModernRPGBUNDLEV701", "bonus-ue-packs/modern_rpg_deep_scrape.json", 2),
    ("3de8574e", "Procedural Caves", "ProceduralCaves", "bonus-ue-packs/caves_deep_scrape.json", 2),
    ("1c9bd220", "Simple Multiplayer Survival", "SimpleMultiplayerSurvival", "bonus-ue-packs/survival_deep_scrape.json", 2),
    ("ce290939", "Heroic Flight", "+HeroicFlight", "wave8-new-packs/heroic_flight_deep_scrape.json", 2),
    ("078d4294", "Companion Component", "+CompanionComponent", "wave8-new-packs/companion_component_deep_scrape.json", 2),
    ("a9d62d71", "Replicated Grab System", "+GrabSystem", "wave8-new-packs/replicated_grab_deep_scrape.json", 2),
    ("223a9cc2", "Slice Mesh", "SliceMeshShootMatrixSlowB", "wave8-new-packs/slice_mesh_bullet_time_deep_scrape.json", 2),
    ("b4773e74", "Dunpix customization", "+DUWepCustSys", "wave8-new-packs/dunpix_weapon_custom_deep_scrape.json", 2),
    ("9c88eecb", "Adventurer’s Inventory Kit", "AdventurerSInventoryKit", "wave8-new-packs/adventurers_inventory_deep_scrape.json", 2),
    ("bfaa16e9", "Athena AI", ":AthenaAIb49cc9630022V8", SHARED, 0),
    ("7ac4ef3c", "World Director PRO", ":WorldDir477e3e61a910V11", SHARED, 0),
    ("6c680284", "Advanced Stamina", ":Advancedac79702367fdV1", SHARED, 0),
    ("6b54716a", "NPC Eyes", ":NPCEyesS9dd5796ed7feV11", SHARED, 0),
    ("6212ccdd", "CrowdSim", ":CrowdSim76a5a120b75dV11", SHARED, 0),
    ("70626312", "Advanced Flock", ":Advancedec584d1bcfc9V12", SHARED, 0),
    ("f927d9eb", "MAUT", ":Multipla4529c8cbccf6V8", "wave8-new-packs/multipla_plugin_deep_scrape.json", 0),
]
# 01_ocean_audit.md table 1. No launcher manifest available for these.
OCEAN = {"OceanAnimalsMegaPack": (460, 3), "OceanMonsterFish": (232, 5),
         "OceanMonsterFish_02": (224, 5), "OceanMonsterFish_03": (358, 3)}
GAMES = {
    "RainGame (including subprojects)": "j3games/raingame",
    "Lluvia Negra subset": "j3games/raingame/lluvia-negra",
    "Xtricky": "j3games/xtricky", "Suprasurfer": "suprasurfer",
    "3JSurfTricky": "j3games/3jsurftricky", "SurfMechanics": "j3games/surfmechanics",
    "Tartarus": "j3games/tartarus", "TekkaJem": "jem+tekkaman movie/tekkajem game",
    "Spider City": "j3games/spider-city", "ApexCity": "j3games/apexcity",
    "Cybercity": "j3games/cybercity-main", "HumanKit": "j3games/xirtus-humankit",
    "Rosebud animation code only": "j3games/rosebud/src/anim",
    "Water Pro archive": "j3games/Three.js Water Pro v3.5.1.zip",
    "Skate archive": "j3games/skate-threejs-main.zip",
}
CODE = {".js", ".jsx", ".mjs", ".ts", ".tsx", ".cs", ".c", ".cc", ".cpp", ".h",
        ".hpp", ".rs", ".wgsl", ".glsl", ".usf", ".ush"}
EXCLUDE = {".git", "node_modules", "target", "dist", "build", ".cache", ".next",
           ".venv", "__pycache__", "coverage", "release"}


def read_log(path):
    """Handle compacted and append-only launcher ledgers. Tombstones are history."""
    latest, history = {}, {}
    errors = 0
    if not path.exists():
        return [], 1
    with path.open("rb") as stream:
        for line in stream:
            try:
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError
                if "entries" in item and "id" not in item:
                    continue
                key = item["id"]
                if item.get("deleted"):
                    latest.pop(key, None)
                elif isinstance(item.get("files"), list) and item["files"]:
                    history[key] = latest[key] = item
                else:
                    raise ValueError
            except (ValueError, KeyError, TypeError):
                errors += 1
    return [(item, key in latest) for key, item in history.items()], errors


def scan(root, skip=()):
    """Walk ordinary files only. Never traverse symlinks, even in root ancestors."""
    files, issues = {}, 0
    try:
        if any(part.is_symlink() for part in (root, *root.parents)):
            return {}, 1
        if not root.exists():
            return {}, 0
        if root.is_file():
            return {root.name: root.stat().st_size}, 0
    except OSError:
        return {}, 1
    pending = [(root, "")]
    while pending:
        folder, prefix = pending.pop()
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    if entry.name == ".fab-staging":
                        issues += 1
                        continue
                    if entry.name in skip:
                        continue
                    key = prefix + entry.name
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            pending.append((entry.path, key + "/"))
                        elif entry.is_file(follow_symlinks=False):
                            files[key] = entry.stat(follow_symlinks=False).st_size
                        else:
                            issues += 1
                    except OSError:
                        issues += 1
        except OSError:
            issues += 1
    return files, issues


def expected_files(item, root):
    expected = {}
    for entry in item["files"]:
        key = Path(entry["path"]).relative_to(root)
        size = entry["bytes"]
        if (not key.parts or ".." in key.parts or str(key) in expected
                or type(size) is not int or size < 0):
            raise ValueError("unsafe or duplicate placement entry")
        expected[str(key)] = size
    return expected


def compare(files, expected, issues=0):
    matched = {k for k, size in expected.items() if files.get(k) == size}
    missing = expected.keys() - matched
    if issues:
        state = "incomplete scan"
    elif not files:
        state = "metadata only" if expected else "unavailable"
    elif not expected:
        state = "unmanifested"
    elif not missing:
        state = "size matched"
    elif (matched and not missing.intersection(files)
          and all(k.startswith(("Intermediate/", "Binaries/")) for k in missing)
          and any(k.startswith("Source/") for k in matched)):
        state = "source retained"
    else:
        state = "partial"
    return dict(state=state, issues=issues, files=len(files), bytes=sum(files.values()),
                expected=len(expected), expected_bytes=sum(expected.values()), matched=len(matched),
                wrong_size=len(missing.intersection(files)), extra=len(files.keys()-expected.keys()),
                source=sum(k.startswith("Source/") for k in files),
                packages=sum(k.lower().endswith((".uasset", ".umap")) for k in files),
                expected_packages=sum(k.lower().endswith((".uasset", ".umap")) for k in expected))


def installation(home, key):
    if key.startswith("@"):
        return home / NAR / key[1:]
    if key.startswith(("+", ":")):
        return home / UE / "MyProject" / ("Plugins" if key[0] == ":" else "Content") / key[1:]
    return home / UE / key


def legacy(scrape, name):
    if not scrape:
        return {}
    if "/" not in scrape:
        scrape += "/deep_uasset_scrape.json"
    obj = json.loads((PORTS / scrape).read_text())
    assets = obj["assets"]
    if not isinstance(assets, list):
        # City Sample has a separate all-package archive. This semantic selection
        # has no one-to-one relationship with package files.
        return {"catalog": scrape}
    if scrape == SHARED:
        assets = [a for a in assets if a["path"].startswith((f"Content/{name}/", f"Plugins/{name}/"))]
    return dict(catalog=scrape, selected_paths=len({a["path"] for a in assets}),
                parse_errors=obj["content_summary"].get("parse_errors"))


def code_inventory(root, skip):
    files, issues = scan(root, skip)
    sources = [size for path, size in files.items() if Path(path).suffix.lower() in CODE]
    return dict(files=len(files), bytes=sum(files.values()), code_files=len(sources),
                code_bytes=sum(sources), skipped_or_errors=issues)


def audit(home, shared=Path("/Users/Shared/Epic Games/UE_5.9/Engine")):
    fab = home / EPIC
    records, errors = read_log(fab / "fab/placements.jsonl")
    rows, candidates = [], {}
    city = collections.Counter()
    for uid, name, key, scrape, tier in TARGETS:
        project = installation(home, key)
        roots = {project: ("project", {}, False)}
        issues = 0
        for record, active in records:
            if not str(record.get("listingUid", "")).startswith(uid):
                continue
            try:
                root = Path(record["root"])
                if root == project:
                    origin = "project"
                else:
                    suffix = root.relative_to(fab / "FabLibrary")
                    if ".." in suffix.parts or not suffix.parts[0].endswith("-" + uid):
                        raise ValueError
                    origin = "cache"
                expected = expected_files(record, root)
                if root in roots and roots[root][1] and roots[root][2] == active:
                    raise ValueError
                if root not in roots or active or not roots[root][2]:
                    roots[root] = (origin, expected, active)
            except (IndexError, ValueError, KeyError, TypeError):
                issues += 1
        copies = []
        for root, (origin, expected, active) in roots.items():
            files, skipped = scan(root)
            summary = compare(files, expected, skipped)
            copies.append(dict(location=origin, current=active, **summary))
            if uid == "4898e707" and origin == "project":
                city = collections.Counter((Path(k).name, v) for k,v in files.items())
            if uid in ("2909157b", "903037e9") and origin == "project":
                candidates[name] = collections.Counter((Path(k).name, v) for k,v in expected.items())
        best = max(copies, key=lambda c: (c["state"] == "size matched", c["matched"], c["files"], c["expected"]))
        if issues or (best["state"] != "size matched" and any(c["issues"] for c in copies)):
            best = dict(best, state="incomplete scan")
        row = dict(name=name, tier=tier, copies=copies, invalid_records=issues,
                   **best, **legacy(scrape, project.name))
        if name in candidates:
            row["city_name_size_candidates"] = sum((city & candidates[name]).values())
        rows.append(row)
    for name, (assets, maps) in OCEAN.items():
        copies = []
        for origin, key in (("project", "+"), ("staging", "@")):
            files, skipped = scan(installation(home, key + name))
            copy = compare(files, {}, skipped)
            copy.update(location=origin, maps=sum(k.endswith(".umap") for k in files))
            if not skipped and files and (copy["maps"] != maps or copy["packages"] != assets + maps):
                copy["state"] = "partial"
            copies.append(copy)
        best = max(copies, key=lambda c: c["packages"])
        rows.append(dict(name=name, tier=2, copies=copies, historic_maps=maps,
                         historic_packages=assets + maps, **best, **legacy(SHARED, name)))
    games = {name: code_inventory(home / "Projects" / path, EXCLUDE) for name,path in GAMES.items()}
    engine = {part: code_inventory(shared / part, {"Intermediate", "Binaries", "ThirdParty"})
              for part in ("Source", "Plugins", "Shaders")}
    return dict(schema="foreplay.rewrite_sources/1", placements_errors=errors, products=rows,
                games=games, engine=engine,
                studies=sorted(p.name for p in PORTS.glob("ue59-*") if p.is_dir()))


def validate(data):
    if data["schema"] != "foreplay.rewrite_sources/1":
        raise ValueError("unknown source audit schema")
    rows = data["products"]
    if [r["name"] for r in rows] != [t[1] for t in TARGETS] + list(OCEAN):
        raise ValueError("target drift")
    if set(data["games"]) != set(GAMES):
        raise ValueError("game coverage changed")
    known = {str(p.relative_to(PORTS)) for p in PORTS.glob("*/*scrape.json")}
    if {r["catalog"] for r in rows if "catalog" in r} != known:
        raise ValueError("scrape without target or missing legacy catalog")
    for row in rows:
        for c in [row, *row["copies"]]:
            if not 0 <= c["matched"] <= min(c["files"], c["expected"]):
                raise ValueError("impossible placement count")
            if c["extra"] + c["matched"] + c["wrong_size"] != c["files"]:
                raise ValueError("file totals disagree")
            if c["state"] == "size matched" and (
                    not c["expected"] or c["matched"] != c["expected"] or c["issues"]
                    or c["bytes"] < c["expected_bytes"]
                    or (not c["extra"] and c["bytes"] != c["expected_bytes"])):
                raise ValueError("unsubstantiated placement")
            if c["packages"] > c["files"] or c["expected_packages"] > c["expected"]:
                raise ValueError("impossible package count")
        if row["name"] in OCEAN and row["historic_packages"] != sum(OCEAN[row["name"]]):
            raise ValueError("ocean baseline changed")


def report(data):
    validate(data)
    lines = ["# Rewrite source inventory", "",
             "Generated by `scripts/audit_port_sources.py`. See [the review](README.md) for scope, recovery order and limitations.", "",
             f"Placement log errors or missing logs: {data['placements_errors']}. "
             "The best local copy is shown per product. JSON keeps installations separate, including removed caches. "
             "Historical selections are distinct paths in legacy semantic scrapes. They are not full package parses.", "",
             "| Product | Status | Location | Matched / manifest files | Visible bytes | Manifest bytes | Packages visible / expected | Legacy selections |",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    for r in data["products"]:
        fmt = lambda n: f"{n:,}" if n is not None else "—"
        sel = fmt(r.get("selected_paths"))
        if r.get("parse_errors"):
            sel += f" ({r['parse_errors']} parse error)"
        if r.get("catalog"):
            sel = f"[{sel}](../{r['catalog']})"
        exp = r.get("historic_packages", r["expected_packages"])
        pair = f"{r['matched']:,} / {r['expected']:,}" if r["expected"] else "—"
        lines.append(f"| {r['name']} | {r['state']} | {r['location']} | {pair} | {r['bytes']:,} | "
                     f"{fmt(r['expected_bytes'] if r['expected'] else None)} | {r['packages']:,} / {exp:,} | {sel} |")
    lines += ["", "## Other source trees", "",
              "Regular files only. The two ZIPs are counted as containers. A zero code count for a container says nothing about its contents. "
              "The engine count excludes ThirdParty, Binaries and Intermediate. Skipped links and read errors leave an incomplete scan.", "",
              "| Tree | Files | Bytes | Code files | Code bytes | Skipped or errors |", "|---|---:|---:|---:|---:|---:|"]
    for k, item in [*data["games"].items(), *((f"UE 5.9 {k}", v) for k,v in data["engine"].items())]:
        lines.append(f"| {k} | {item['files']:,} | {item['bytes']:,} | {item['code_files']:,} | "
                     f"{item['code_bytes']:,} | {item['skipped_or_errors']:,} |")
    lines += ["", "The UE 5.9 engine umbrella covers these separate architecture studies. "
              "Installed headers and editor binaries do not establish a complete implementation source checkout.", "",
              ", ".join(f"[{s[5:]}](../{s}/)" for s in data["studies"]) + "."]
    return "\n".join(lines) + "\n"


def destination(name):
    if not name:
        return OUTPUT
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}",name):
        raise ValueError("expected a simple lowercase snapshot name")
    return OUTPUT/"snapshots"/name


def snapshot_report(data, named):
    text = report(data)
    if named:
        text = text.replace("](../", "](../../../").replace("](README.md)", "](../../README.md)")
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--refresh", metavar="NAME", help="write a fresh named snapshot, never overwrite")
    group.add_argument("--check", nargs="?", const="", metavar="NAME", help="verify original or named snapshot offline")
    args = parser.parse_args()
    folder = destination(args.refresh or args.check)
    path, table = folder/"inventory.json", folder/"inventory.md"
    if args.check is not None:
        data = json.loads(path.read_text())
        if table.read_text() != snapshot_report(data, bool(args.check)):
            raise SystemExit("inventory table is stale")
        print(f"Verified {len(data['products'])} product rows, {len(data['games'])} game references")
        return
    if args.refresh and folder.exists():
        raise SystemExit("choose an unused snapshot name")
    data = audit(Path.home())
    text = snapshot_report(data, bool(args.refresh))
    if args.refresh:
        folder.mkdir(parents=True, exist_ok=False)
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
        table.write_text(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
