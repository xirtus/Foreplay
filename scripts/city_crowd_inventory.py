#!/usr/bin/env python3
"""Read-only inventory of the local City Sample Crowds UAsset reference.

This is a loose-directory corpus (no .uproject, not an .mhpkg ZIP).  The
summary parser in ``ue_deep_uasset_scrape.parse_uasset_binary`` already reads
UE5 package headers, name maps, imports and exports, so this script reuses it
instead of adding another binary parser.  It never executes asset content and
never writes inside the corpus.

Usage:

    python3 scripts/city_crowd_inventory.py \
        /Users/xmacbookm5/Projects/persona/city-crowd-reference/CitySampleCrowd \
        --out docs/persona/city-crowd-reference-inventory.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ue_deep_uasset_scrape import parse_uasset_binary  # noqa: E402

DEFAULT_ROOT = Path(
    os.environ.get(
        "CITY_CROWD_REFERENCE",
        "/Users/xmacbookm5/Projects/persona/city-crowd-reference/CitySampleCrowd",
    )
)

# Path classes used for the human-readable table.  Keep these independent from
# display names embedded in the assets.
SEX_ID_RE = re.compile(r"/(Male|Female)/([mf_\d]+)/")
TIER_RE = re.compile(r"/(NormalWeight|OverWeight|UnderWeight)/")
ID_RE = re.compile(r"/(m_\d+|f_\d+)/")
PACKAGE_PREFIX = "/Game/CitySampleCrowd/"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_dna_streams(path: Path) -> list[dict[str, Any]]:
    """Find ``DNA\\0`` signatures whose following version looks like DNA 2.x.

    The name table can contain the four ASCII bytes ``DNA\\0`` (for example as
    the tail of the ``DNA`` FName followed by its hash), so the version field
    is validated before a signature is retained.  No DNA payload is decoded.
    """

    signatures: list[dict[str, Any]] = []
    seen_offsets: set[int] = set()
    overlap = b""
    base = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            data = overlap + chunk
            cursor = 0
            while True:
                at = data.find(b"DNA\x00", cursor)
                if at < 0:
                    break
                cursor = at + 1
                if at + 8 > len(data):
                    continue
                version = data[at + 4 : at + 8]
                little = struct.unpack("<HH", version)
                big = struct.unpack(">HH", version)
                absolute = base + at - len(overlap)
                if absolute in seen_offsets:
                    continue
                if little[0] == 2 and little[1] <= 32:
                    seen_offsets.add(absolute)
                    signatures.append(
                        {
                            "offset": absolute,
                            "version": "%d.%d" % little,
                            "endian": "little",
                        }
                    )
                elif big[0] == 2 and big[1] <= 32:
                    seen_offsets.add(absolute)
                    signatures.append(
                        {
                            "offset": absolute,
                            "version": "%d.%d" % big,
                            "endian": "big",
                        }
                    )
            base += len(chunk)
            overlap = data[-8:]
    return signatures


def _package_name(relative: str) -> str:
    return PACKAGE_PREFIX + relative[: -len(".uasset")]


def classify_role(relative: str) -> str:
    if relative.startswith("Maps/"):
        return "map"
    if relative.startswith("Blueprints/"):
        return "blueprint"
    if relative.startswith("AssetGuidelines/"):
        return "asset_guideline"
    if relative.startswith("Character/Accessories/"):
        return "accessory"
    if relative.startswith("Character/Anims/"):
        return "animation"
    if "/GroomBindings/" in relative:
        return "groom_binding"
    if re.search(r"/(Male|Female)/[mf]_\d+/Hair/", relative):
        return "identity_hair"
    if "/Face/" in relative:
        return "face_mesh"
    if re.search(r"/(Male|Female)/(NormalWeight|OverWeight|UnderWeight)/Meshes/", relative):
        return "body_outfit_mesh"
    if re.search(r"/(Male|Female)/(NormalWeight|OverWeight|UnderWeight)/Textures/", relative):
        return "body_outfit_texture"
    if re.search(r"/(Male|Female)/(NormalWeight|OverWeight|UnderWeight)/Materials/", relative):
        return "body_outfit_material"
    if re.search(r"/(Male|Female)/(NormalWeight|OverWeight|UnderWeight)/Rig/", relative):
        return "body_rig"
    if re.search(r"/(Male|Female)/[mf]_\d+/", relative):
        return "identity_material_texture"
    if re.match(r"Character/(Male|Female)/(Rig|Textures)/", relative):
        return "sex_shared_rig_texture"
    if relative.startswith("Character/Shared/"):
        return "shared"
    return "other"


def texture_category(relative: str) -> str:
    if relative.startswith("Character/Shared/Textures/Hair/"):
        return "shared_hair_brow_lash"
    if relative.startswith("Character/Shared/Textures/"):
        return "shared_other_texture"
    if relative.startswith("Character/Shared/Materials/"):
        return "shared_material_texture"
    if re.search(r"/[mf]_\d+/Hair/", relative):
        return "identity_hair_texture"
    if re.search(r"/(NormalWeight|OverWeight|UnderWeight)/Textures/", relative):
        return "outfit_texture"
    if re.search(r"/[mf]_\d+/Textures/", relative):
        return "identity_lodnormal_texture"
    if relative.startswith("Character/Accessories/"):
        return "accessory_texture"
    if relative.startswith("Character/Anims/"):
        return "animation_texture"
    if relative.startswith("Maps/"):
        return "map_texture"
    if re.match(r"Character/(Male|Female)/Textures/", relative):
        return "sex_shared_texture"
    return "other"


def is_dna_asset_class(parsed: dict[str, Any], export: tuple[int, int, int, str]) -> bool:
    class_index = export[0]

    def resolved(index: int) -> str:
        if index < 0:
            pos = -index - 1
            return parsed["imports"][pos][3] if pos < len(parsed["imports"]) else ""
        if index > 0:
            pos = index - 1
            return parsed["exports"][pos][3] if pos < len(parsed["exports"]) else ""
        return ""

    return resolved(class_index) in {"DNAAsset", "DNA"}


def export_class(parsed: dict[str, Any], export: tuple[int, int, int, str]) -> str:
    index = export[0]
    if index < 0:
        pos = -index - 1
        return parsed["imports"][pos][3] if pos < len(parsed["imports"]) else ""
    if index > 0:
        pos = index - 1
        return parsed["exports"][pos][3] if pos < len(parsed["exports"]) else ""
    return ""


def resolved_package_imports(parsed: dict[str, Any]) -> set[str]:
    return {
        imp[3]
        for imp in parsed["imports"]
        if imp[1] == "Package" and imp[3].startswith(PACKAGE_PREFIX)
    }


def inventory(root: Path, *, hash_files: bool = True, with_files: bool = True) -> dict[str, Any]:
    root = root.resolve()
    paths = sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in {".uasset", ".umap"}
    )
    if not paths:
        raise ValueError("no .uasset/.umap files under %s" % root)

    parsed_by_rel: dict[str, dict[str, Any]] = {}
    file_records: list[dict[str, Any]] = []
    digests: list[str] = []
    total_bytes = 0
    role_counts: dict[str, Counter[str]] = defaultdict(Counter)
    role_bytes: Counter[str] = Counter()
    top_counts: dict[str, Counter[str]] = defaultdict(Counter)
    top_bytes: Counter[str] = Counter()
    package_versions: Counter[str] = Counter()
    class_counts: Counter[str] = Counter()
    texture_categories: Counter[str] = Counter()
    textures: list[str] = []

    for path in paths:
        relative = path.relative_to(root).as_posix()
        parsed = parse_uasset_binary(path)
        if parsed is None:
            raise ValueError("UAsset header parse failed for %s" % relative)
        parsed_by_rel[relative] = parsed
        size = path.stat().st_size
        total_bytes += size
        role = classify_role(relative)
        role_counts[role][parsed["primary_class"]] += 1
        role_bytes[role] += size
        top = relative.split("/", 1)[0]
        top_counts[top][parsed["primary_class"]] += 1
        top_bytes[top] += size
        class_counts[parsed["primary_class"]] += 1
        package_versions[f"{parsed['legacy_ver']}/{parsed['ue4']}/{parsed['ue5']}"] += 1

        record = {
            "path": relative,
            "bytes": size,
            "primary_class": parsed["primary_class"],
            "role": role,
        }
        if hash_files:
            record["sha256"] = sha256_file(path)
            digests.append(f"{relative}\t{size}\t{record['sha256']}\n")
        if with_files:
            file_records.append(record)

        if parsed["primary_class"] in {"Texture2D", "Texture2DArray"}:
            textures.append(relative)
            texture_categories[texture_category(relative)] += 1

    # ---- content-reference graph (package imports only; no execution) ----
    package_importers: dict[str, set[str]] = defaultdict(set)
    referenced_packages: Counter[str] = Counter()
    for relative, parsed in parsed_by_rel.items():
        for package in resolved_package_imports(parsed):
            referenced_packages[package] += 1
            package_importers[package].add(relative)

    shared_texture_paths = {
        relative for relative in textures
        if relative.startswith("Character/Shared/Textures/")
        or relative.startswith("Character/Shared/Materials/")
    }
    shared_texture_referenced = {
        relative for relative in shared_texture_paths
        if package_importers[_package_name(relative)]
    }
    shared_texture_unreferenced = sorted(shared_texture_paths - shared_texture_referenced)

    # ---- faces and identities ----
    identities: list[dict[str, Any]] = []
    for sex_dir in ("Male", "Female"):
        for face in sorted(
            relative for relative in parsed_by_rel
            if re.match(r"Character/%s/[mf]_\d+/Face/" % sex_dir, relative)
        ):
            ident = ID_RE.search("/" + face).group(1)
            parsed = parsed_by_rel[face]
            path = root / face
            dna_streams = find_dna_streams(path)
            morph_targets = sorted(
                export[3] for export in parsed["exports"]
                if export_class(parsed, export) == "MorphTarget"
            )
            hair_assets = sorted(
                relative for relative, other in parsed_by_rel.items()
                if other["primary_class"] == "GroomAsset"
                and relative.startswith(f"Character/{sex_dir}/{ident}/Hair/")
            )
            binding_count = sum(
                1 for relative in parsed_by_rel
                if relative.startswith(f"Character/{sex_dir}/GroomBindings/GB_{ident}_")
            )
            identities.append(
                {
                    "id": ident,
                    "sex": sex_dir.lower(),
                    "face": face,
                    "face_bytes": (root / face).stat().st_size,
                    "dna_stream_count": len(dna_streams),
                    "dna_stream_versions": sorted({s["version"] for s in dna_streams}),
                    "dna_stream_offsets": [s["offset"] for s in dna_streams],
                    "dna_asset_class_exports": sum(
                        1 for export in parsed["exports"] if is_dna_asset_class(parsed, export)
                    ),
                    "morph_target_exports": morph_targets,
                    "facial_name_entries": sum(
                        1 for name in parsed["names"] if name.startswith("FACIAL_")
                    ),
                    "local_groom_assets": hair_assets,
                    "local_groom_names": sorted(Path(rel).stem for rel in hair_assets),
                    "groom_binding_count": binding_count,
                    "body_type_folders": sorted({
                        TIER_RE.search("/" + other).group(1)
                        for other in parsed_by_rel
                        if TIER_RE.search("/" + other)
                        and f"/{sex_dir}/" in ("/" + other)
                    }),
                }
            )

    # ---- body weight tiers ----
    weight_tiers: list[dict[str, Any]] = []
    for sex_dir in ("Male", "Female"):
        for tier in ("NormalWeight", "OverWeight", "UnderWeight"):
            prefix = f"Character/{sex_dir}/{tier}/"
            members = {
                relative: parsed for relative, parsed in parsed_by_rel.items()
                if relative.startswith(prefix)
            }
            meshes = sorted(Path(rel).stem for rel, p in members.items()
                            if p["primary_class"] == "SkeletalMesh")
            token_by_tier = {
                "NormalWeight": "nrw", "OverWeight": "ovw", "UnderWeight": "unw"
            }
            token = token_by_tier[tier]
            stem_prefix = f"{'m' if sex_dir == 'Male' else 'f'}_tal_{token}_"
            garment_stems = sorted(
                stem[len(stem_prefix):] for stem in meshes
                if stem.startswith(stem_prefix) and stem[len(stem_prefix):] not in {"body", "base"}
            )
            weight_tiers.append(
                {
                    "sex": sex_dir.lower(),
                    "tier": tier,
                    "skeletal_meshes": len(meshes),
                    "mesh_names": meshes,
                    "garment_mesh_variants": garment_stems,
                    "garment_variant_count": len(garment_stems),
                    "materials": sum(1 for p in members.values()
                                     if p["primary_class"] == "MaterialInstanceConstant"),
                    "textures": sum(1 for p in members.values()
                                    if p["primary_class"] in {"Texture2D", "Texture2DArray"}),
                    "physics_assets": sum(1 for p in members.values()
                                         if p["primary_class"] == "PhysicsAsset"),
                }
            )

    # ---- grooms ----
    groom_assets = sorted(
        (relative, parsed) for relative, parsed in parsed_by_rel.items()
        if parsed["primary_class"] == "GroomAsset"
    )
    groom_style_counts = Counter(Path(rel).stem for rel, _ in groom_assets)
    cards_sets: dict[str, list[int]] = defaultdict(list)
    helmet_sets: dict[str, list[int]] = defaultdict(list)
    for relative, parsed in parsed_by_rel.items():
        if parsed["primary_class"] != "StaticMesh" or "/Hair/" not in relative:
            continue
        stem = Path(relative).stem
        match = re.match(r"(.*)_CardsMesh_Group0_LOD(\d+)$", stem)
        if match:
            cards_sets[match.group(1)].append(int(match.group(2)))
        match = re.match(r"(.*)_Helmet_LOD(\d+)E?$", stem) or re.match(r"(.*)_Mesh_LOD(\d+)$", stem)
        if match:
            helmet_sets[match.group(1)].append(int(match.group(2)))

    bindings = {
        relative: parsed for relative, parsed in parsed_by_rel.items()
        if parsed["primary_class"] == "GroomBindingAsset"
    }
    binding_style_counts: Counter[str] = Counter()
    binding_styles_by_identity: dict[str, set[str]] = defaultdict(set)
    binding_targets: set[str] = set()
    for relative, parsed in bindings.items():
        stem = Path(relative).stem
        try:
            style = stem.split("_FaceMesh_", 1)[1]
        except IndexError:
            style = "?"
        binding_style_counts[style] += 1
        match = re.match(r"GB_(m_\d+|f_\d+)_", stem)
        if match:
            binding_styles_by_identity[match.group(1)].add(style)
        for package in resolved_package_imports(parsed):
            binding_targets.add(package)
    missing_binding_targets = sorted(
        package for package in binding_targets
        if not (root / (package[len(PACKAGE_PREFIX):] + ".uasset")).is_file()
    )

    # ---- classes per role, top-level directories ----
    def count_map(counter: Counter[str]) -> dict[str, int]:
        return dict(sorted(counter.items(), key=lambda item: (-item[1], item[0])))

    roles = {
        role: {
            "files": sum(counts.values()),
            "bytes": role_bytes[role],
            "classes": count_map(counts),
        }
        for role, counts in sorted(role_counts.items())
    }
    top_level = {
        top: {
            "files": sum(counts.values()),
            "bytes": top_bytes[top],
            "classes": count_map(counts),
        }
        for top, counts in sorted(top_counts.items())
    }

    # ---- shared path references ----
    shared_areas: Counter[str] = Counter()
    for relative in shared_texture_paths:
        if relative.startswith("Character/Shared/Textures/"):
            rest = relative[len("Character/Shared/Textures/") :]
            shared_areas["Textures/" + (rest.split("/", 1)[0] if "/" in rest else "<root>")] += 1
        elif relative.startswith("Character/Shared/Materials/"):
            rest = relative[len("Character/Shared/Materials/") :]
            shared_areas["Materials/" + (rest.split("/", 1)[0] if "/" in rest else "<root>")] += 1

    manifest_sha = None
    if hash_files:
        manifest_sha = hashlib.sha256("".join(digests).encode("utf-8")).hexdigest()

    return {
        "schema": "city-crowd-reference-inventory/v1",
        "root": str(root),
        "read_only": True,
        "file_count": len(paths),
        "total_bytes": total_bytes,
        "digest_scope": "all files; sha256 over relative-path, byte-size and file sha256 manifest",
        "manifest_sha256": manifest_sha,
        "package_versions": count_map(package_versions),
        "classes": count_map(class_counts),
        "roles": roles,
        "top_level": top_level,
        "identities": identities,
        "weight_tiers": weight_tiers,
        "grooms": {
            "asset_packages": len(groom_assets),
            "distinct_styles": len(groom_style_counts),
            "style_package_counts": count_map(groom_style_counts),
            "assets": [
                {"path": rel, "style": Path(rel).stem, "bytes": (root / rel).stat().st_size}
                for rel, _ in groom_assets
            ],
            "cards_mesh_sets": len(cards_sets),
            "cards_mesh_static_meshes": sum(len(v) for v in cards_sets.values()),
            "cards_mesh_lods": {
                key: sorted(value) for key, value in sorted(cards_sets.items())
            },
            "helmet_sets": len(helmet_sets),
            "helmet_static_meshes": sum(len(v) for v in helmet_sets.values()),
            "helmet_lods": {
                key: sorted(value) for key, value in sorted(helmet_sets.items())
            },
            "binding_assets": len(bindings),
            "binding_style_counts": count_map(binding_style_counts),
            "binding_styles_per_identity": {
                key: len(value) for key, value in sorted(binding_styles_by_identity.items())
            },
            "binding_referenced_packages": len(binding_targets),
            "binding_missing_targets": missing_binding_targets,
        },
        "textures": {
            "texture2d_plus_array": len(textures),
            "categories": count_map(texture_categories),
            "shared_definitions": len(shared_texture_paths),
            "shared_referenced": len(shared_texture_referenced),
            "shared_unreferenced": shared_texture_unreferenced,
            "shared_texture_subareas": count_map(shared_areas),
            "top_referenced_shared": [
                {"importers": count, "package": package}
                for package, count in sorted(
                    ((package, len(package_importers[package]))
                     for package in {_package_name(x) for x in shared_texture_paths}),
                    key=lambda item: (-item[1], item[0]),
                )[:15]
            ],
        },
        "package_references": {
            "distinct_game_packages": len(referenced_packages),
            "total_game_package_imports": sum(
                1 for parsed in parsed_by_rel.values()
                for package in resolved_package_imports(parsed)
            ),
        },
        "files": file_records if with_files else [],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path, default=None,
                        help="write JSON here instead of stdout")
    parser.add_argument("--no-hash", action="store_true",
                        help="skip full-file SHA-256 (fast metadata-only run)")
    parser.add_argument("--no-files", action="store_true",
                        help="omit the per-file record list from the JSON")
    args = parser.parse_args()
    result = inventory(args.root, hash_files=not args.no_hash, with_files=not args.no_files)
    text = json.dumps(result, indent=1, sort_keys=True) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
        print("wrote", args.out, "files:", result["file_count"], "bytes:", result["total_bytes"])
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
