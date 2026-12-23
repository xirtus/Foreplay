#!/usr/bin/env python3
"""Normalize the UE 5.9 GroomCppProbe commandlet TSV into JSON and a text view.

The C++ module, the build recipe, and the Unreal-side workarounds live under
scripts/ue_persona_groom_cpp_probe_src/.  This script does not start Unreal; it
only parses the commandlet's measured output and validates the guide binary.

Usage:
    python3 scripts/ue_persona_groom_cpp_probe.py \
        --raw port_mounts/persona-mc-tina-groom-cpp-raw.txt \
        --guides port_mounts/persona-mc-tina-groom-cpp-guides.bin \
        --full-vertices port_mounts/persona-mc-tina-groom-cpp-strand-vertices.bin \
        --strand-meta port_mounts/persona-mc-tina-groom-cpp-strand-meta.bin \
        --json port_mounts/persona-mc-tina-groom-cpp.json \
        --txt port_mounts/persona-mc-tina-groom-cpp.txt \
        --manifest port_mounts/persona-mc-tina-groom-cpp-strand-manifest.json
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import struct
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
HASH_DESCRIPTION = (
    "FNV-1a 64-bit over the in-memory little-endian FVector3f bytes "
    "(x,y,z as three float32 per vertex) in FHairDescription vertex order; "
    "non-cryptographic"
)


def _floats(parts):
    return [float(x) for x in parts]


def _ints(parts):
    return [int(x) for x in parts]


def parse_raw(path: Path):
    lines = path.read_text().splitlines()
    if not lines or lines[0] != "#MC_TINA_GROOM_CPP_PROBE_V1":
        raise ValueError("unexpected raw header")

    result = {
        "engine": None,
        "asset_count": None,
        "assets": [],
        "guidebin": [],
        "guidebin_ok": None,
        "fullbin": {"vertex": None, "strand": None},
        "fullbin_ok": {"vertex": None, "strand": None},
        "done": None,
    }
    cur = None

    def finish():
        nonlocal cur
        if cur is not None:
            result["assets"].append(cur)
            cur = None

    for line in lines[1:]:
        parts = line.split("\t")
        tag = parts[0]
        if tag == "ASSET":
            finish()
            cur = {"asset_order": len(result["assets"]), "package_path": parts[1]}
            cur["load_ok"] = None
            cur["hair_groups_info"] = []
            cur["samples_all"] = []
            cur["samples_guides"] = []
            cur["strand_groups"] = []
            cur["dgroups"] = []
        elif tag == "ENGINE":
            result["engine"] = parts[1]
        elif tag == "ASSET_COUNT":
            result["asset_count"] = int(parts[1])
        elif tag == "GUIDEBIN":
            result["guidebin"].append({
                "path": parts[1],
                "guide_strands": int(parts[2]),
                "guide_vertices": int(parts[3]),
                "bytes": int(parts[4]),
            })
        elif tag == "GUIDEBIN_OK":
            result["guidebin_ok"] = bool(int(parts[1]))
        elif tag == "FULLBIN_VERTEX":
            result["fullbin"]["vertex"] = {
                "path": parts[1], "bytes": int(parts[2]), "triples": int(parts[3])
            }
        elif tag == "FULLBIN_STRAND":
            result["fullbin"]["strand"] = {
                "path": parts[1], "bytes": int(parts[2]), "records": int(parts[3])
            }
        elif tag == "FULLBIN_VERTEX_OK":
            result["fullbin_ok"]["vertex"] = bool(int(parts[1]))
        elif tag == "FULLBIN_STRAND_OK":
            result["fullbin_ok"]["strand"] = bool(int(parts[1]))
        elif tag == "DONE":
            result["done"] = bool(int(parts[1]))
        elif cur is None:
            result[tag.lower()] = parts[1:]
        elif tag == "LOAD":
            cur["load_ok"] = bool(int(parts[1]))
        elif tag == "OBJECT":
            cur["object_path"] = parts[1]
        elif tag == "LOADOBJECT_RESULT":
            cur.setdefault("load_diagnostics", {})["loadobject_result"] = int(parts[1])
        elif tag == "OBJECT_PATH_TO_PACKAGE":
            cur.setdefault("load_diagnostics", {})["package_name"] = parts[1]
        elif tag == "PACKAGE_EXISTS":
            cur.setdefault("load_diagnostics", {})["package_exists"] = int(parts[1])
        elif tag == "CONVERT_OK":
            cur.setdefault("load_diagnostics", {})["convert_ok"] = int(parts[1])
            cur["load_diagnostics"]["converted_filename"] = parts[2]
        elif tag == "CONVERTED_IFILE_EXISTS":
            cur.setdefault("load_diagnostics", {})["converted_ifile_exists"] = int(parts[1])
        elif tag == "CONVERTED_PLATFORMFILE_EXISTS":
            cur.setdefault("load_diagnostics", {})["converted_platformfile_exists"] = int(parts[1])
        elif tag == "PROCESS_CWD":
            cur.setdefault("load_diagnostics", {})["process_cwd"] = parts[1]
        elif tag == "CONVERTED_ABS":
            cur.setdefault("load_diagnostics", {})["converted_abs"] = parts[1].split("\texists=")[0]
            if "\texists=" in line:
                cur["load_diagnostics"]["converted_abs_exists"] = int(line.rsplit("\texists=", 1)[1])
        elif tag == "PACKAGE_EXISTS_WITH_FILENAME":
            cur.setdefault("load_diagnostics", {})["package_exists_with_filename"] = int(parts[1])
        elif tag == "LOAD_PACKAGE_LOCALPATH":
            cur.setdefault("load_diagnostics", {})["load_package_localpath"] = int(parts[1])
            cur["load_diagnostics"]["localpackage_object_count"] = None
        elif tag == "FIND_OBJECT_LOCALPATH":
            cur.setdefault("load_diagnostics", {})["find_object_localpath"] = int(parts[1])
        elif tag == "LOCALPACKAGE_OBJECT_COUNT":
            cur.setdefault("load_diagnostics", {})["localpackage_object_count"] = int(parts[1])
        elif tag == "HGINFO_COUNT":
            cur["hair_groups_info_count"] = int(parts[1])
        elif tag == "HGINFO":
            cur["hair_groups_info"].append({
                "group_list_index": int(parts[1]),
                "group_index": int(parts[2]),
                "group_id": int(parts[3]),
                "group_name": parts[4],
                "num_curves": int(parts[5]),
                "num_guides": int(parts[6]),
                "num_curve_vertices": int(parts[7]),
                "num_guide_vertices": int(parts[8]),
                "max_curve_length": float(parts[9]),
                "flags": int(parts[10]),
                "lod_info_count": int(parts[11]),
            })
        elif tag == "DESC":
            cur["description"] = {
                k: int(v) for k, v in (x.split("=", 1) for x in parts[1:])
            }
        elif tag == "ATTR_VALID":
            cur["attributes_valid"] = {
                k: bool(int(v)) for k, v in (x.split("=", 1) for x in parts[1:])
            }
        elif tag == "FIRST_STRAND":
            cur["first_strand"] = {
                "strand_index": int(parts[1]),
                "vertex_count": int(parts[2]),
                "guide_flag": int(parts[3]),
                "group_id": int(parts[4]),
                "position": _floats(parts[5:8]),
            }
        elif tag in ("SAMPLE_ALL", "SAMPLE_GUIDE"):
            out_key = "samples_all" if tag == "SAMPLE_ALL" else "samples_guides"
            cur[out_key].append({
                "strand_index": int(parts[1]),
                "vertex_offset": int(parts[2]),
                "position": _floats(parts[3:6]),
            })
        elif tag == "COUNTS":
            v = _ints(parts[1:])
            cur["counts"] = {
                "num_strands": v[0],
                "num_vertices": v[1],
                "sum_strand_vertex_counts": v[2],
                "guide_strands": v[3],
                "guide_vertices": v[4],
                "out_of_range_vertices": v[5],
                "non_finite_vertices": v[6],
                "sum_matches_num_vertices": bool(v[7]),
            }
        elif tag in ("BOUNDS_ALL", "BOUNDS_GUIDES"):
            v = _floats(parts[1:])
            cur["bounds_all" if tag == "BOUNDS_ALL" else "bounds_guides"] = {
                "min": v[:3], "max": v[3:6]
            }
        elif tag in ("HASH_ALL", "HASH_GUIDES"):
            cur["hash_all" if tag == "HASH_ALL" else "hash_guides"] = parts[1]
        elif tag == "FULLSEGMENT_VERTEX":
            cur["full_vertex_segment"] = {
                "asset_index": int(parts[1]),
                "start_index": int(parts[2]),
                "count": int(parts[3]),
                "start_byte": int(parts[4]),
                "byte_size": int(parts[5]),
            }
        elif tag == "FULLSEGMENT_STRAND":
            cur["full_strand_segment"] = {
                "asset_index": int(parts[1]),
                "start_index": int(parts[2]),
                "count": int(parts[3]),
                "start_byte": int(parts[4]),
                "byte_size": int(parts[5]),
            }
        elif tag == "STRANDGROUP":
            cur["strand_groups"].append({
                "group_id": int(parts[1]),
                "strands_including_guides": int(parts[2]),
                "guide_strands": int(parts[3]),
                "vertices_including_guides": int(parts[4]),
                "guide_vertices": int(parts[5]),
            })
        elif tag == "DGROUPS":
            cur["hair_description_groups"] = {
                "valid_by_nonempty": bool(int(parts[1])),
                "count": int(parts[2]),
                "groups": cur["dgroups"],
            }
        elif tag == "DGROUPS_BOUNDS":
            v = _floats(parts[1:])
            cur["hair_description_groups"]["bounds"] = {
                "origin": v[:3],
                "box_extent": v[3:6],
                "sphere_radius": v[6],
            }
        elif tag == "DGROUP":
            cur["dgroups"].append({
                "list_index": int(parts[1]),
                "group_index": int(parts[2]),
                "group_id": int(parts[3]),
                "group_name": parts[4],
                "num_curves": int(parts[5]),
                "num_guides": int(parts[6]),
                "num_curve_vertices": int(parts[7]),
                "num_guide_vertices": int(parts[8]),
                "max_curve_length": float(parts[9]),
                "raw_strands_curves": int(parts[10]),
                "raw_strands_points": int(parts[11]),
                "raw_guides_curves": int(parts[12]),
                "raw_guides_points": int(parts[13]),
            })
        elif tag == "PLATFORM_GROUPS":
            cur["platform_groups_count"] = int(parts[1])
        else:
            # Unknown diagnostic line (kept on the asset record if we are inside one).
            if cur is not None:
                cur.setdefault("extra_lines", []).append(line)

    finish()

    # Derive the non-guide and metadata-consistency fields for every loaded asset.
    for a in result["assets"]:
        if not a.get("load_ok"):
            continue
        c = a["counts"]
        c["non_guide_strands"] = c["num_strands"] - c["guide_strands"]
        c["non_guide_vertices"] = c["num_vertices"] - c["guide_vertices"]
        hgi = a["hair_groups_info"]
        meta = {
            "num_curves": sum(x["num_curves"] for x in hgi),
            "num_guides": sum(x["num_guides"] for x in hgi),
            "num_curve_vertices": sum(x["num_curve_vertices"] for x in hgi),
            "num_guide_vertices": sum(x["num_guide_vertices"] for x in hgi),
        }
        a["hair_groups_info_totals"] = meta
        a["description_totals"] = {
            "num_strands": c["num_strands"],
            "non_guide_strands": c["non_guide_strands"],
            "guide_strands": c["guide_strands"],
            "num_vertices": c["num_vertices"],
            "non_guide_vertices": c["non_guide_vertices"],
            "guide_vertices": c["guide_vertices"],
        }
        a["reconciliation"] = {
            "num_strands_equals_meta_curves_plus_guides": (
                c["num_strands"] == meta["num_curves"] + meta["num_guides"]
            ),
            "guide_strands_equal_meta_guides": (
                c["guide_strands"] == meta["num_guides"]
            ),
            "guide_vertices_equal_meta_guide_vertices": (
                c["guide_vertices"] == meta["num_guide_vertices"]
            ),
            "builder_NumCurveVertices_minus_NonGuideVertices_equals_NonGuideStrands": (
                meta["num_curve_vertices"] - c["non_guide_vertices"] == c["non_guide_strands"]
            ),
            "builder_added_end_control_points": meta["num_curve_vertices"] - c["non_guide_vertices"],
            "note": (
                "HairGroupsInfo.NumCurveVertices counts one more point per ordinary "
                "(non-guide) curve than the source FHairDescription; guide vertices "
                "match NumGuideVertices exactly."
            ),
        }
        for sg in a["strand_groups"]:
            sg["non_guide_strands"] = sg["strands_including_guides"] - sg["guide_strands"]
            sg["non_guide_vertices"] = sg["vertices_including_guides"] - sg["guide_vertices"]

    result["aggregate"] = _aggregate(result["assets"])
    return result


def _aggregate(assets):
    loaded = [a for a in assets if a.get("load_ok")]
    total = {
        "groom_count": len(loaded),
        "num_strands": sum(a["counts"]["num_strands"] for a in loaded),
        "guide_strands": sum(a["counts"]["guide_strands"] for a in loaded),
        "num_vertices": sum(a["counts"]["num_vertices"] for a in loaded),
        "guide_vertices": sum(a["counts"]["guide_vertices"] for a in loaded),
        "hair_groups_info_num_curves": sum(
            a["hair_groups_info_totals"]["num_curves"] for a in loaded
        ),
        "hair_groups_info_num_guides": sum(
            a["hair_groups_info_totals"]["num_guides"] for a in loaded
        ),
        "hair_groups_info_num_curve_vertices": sum(
            a["hair_groups_info_totals"]["num_curve_vertices"] for a in loaded
        ),
        "hair_groups_info_num_guide_vertices": sum(
            a["hair_groups_info_totals"]["num_guide_vertices"] for a in loaded
        ),
    }
    total["non_guide_strands"] = total["num_strands"] - total["guide_strands"]
    total["non_guide_vertices"] = total["num_vertices"] - total["guide_vertices"]
    if loaded:
        total["bounds_all_union"] = {
            "min": [min(a["bounds_all"]["min"][i] for a in loaded) for i in range(3)],
            "max": [max(a["bounds_all"]["max"][i] for a in loaded) for i in range(3)],
        }
        total["bounds_guides_union"] = {
            "min": [min(a["bounds_guides"]["min"][i] for a in loaded) for i in range(3)],
            "max": [max(a["bounds_guides"]["max"][i] for a in loaded) for i in range(3)],
        }
    return total


def _fnv1a64_bytes(data: bytes) -> str:
    h = 14695981039346656037
    for b in data:
        h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def verify_guide_binary(result, guide_path: Path):
    blob = guide_path.read_bytes()
    order = [a for a in result["assets"] if a.get("load_ok")]
    off = 0
    segments = []
    ok = True
    for a in order:
        n = a["counts"]["guide_vertices"]
        size = n * 12
        seg = blob[off:off + size]
        vals = struct.unpack("<%df" % (n * 3), seg) if n else ()
        xs, ys, zs = vals[0::3], vals[1::3], vals[2::3]
        minv = [min(xs), min(ys), min(zs)]
        maxv = [max(xs), max(ys), max(zs)]
        h = _fnv1a64_bytes(seg)
        bounds_ok = all(
            abs(minv[i] - a["bounds_guides"]["min"][i]) < 1e-5 and
            abs(maxv[i] - a["bounds_guides"]["max"][i]) < 1e-5
            for i in range(3)
        )
        hash_ok = h == a["hash_guides"]
        ok = ok and bounds_ok and hash_ok and off + size <= len(blob)
        segments.append({
            "asset_order": a["asset_order"],
            "groom": a["object_path"].rsplit("/", 1)[-1].split(".")[0],
            "offset_bytes": off,
            "guide_vertex_count": n,
            "bytes": size,
            "bounds": {"min": minv, "max": maxv},
            "bounds_matches_raw": bounds_ok,
            "fnv1a64": h,
            "hash_matches_raw": hash_ok,
        })
        off += size
    ok = ok and off == len(blob) and len(blob) == result["guidebin"][0]["bytes"]
    return {
        "path": str(guide_path.relative_to(ROOT)) if guide_path.is_relative_to(ROOT) else str(guide_path),
        "bytes": len(blob),
        "sha256": hashlib.sha256(blob).hexdigest(),
        "float32_triples": len(blob) // 12,
        "triple_bytes": 12,
        "layout": (
            "flat little-endian float32 x,y,z triples; no header. Order: "
            "segments' offset order (asset order in raw), then guide strand in "
            "ascending strand index, then vertex in strand order."
        ),
        "segments": segments,
        "verified_against_raw": bool(ok),
    }


def verify_full_strand_bundle(result, vertex_path: Path, meta_path: Path, guide_path: Path):
    """Round-trip the full vertex buffer through the strand metadata and raw hashes."""

    vblob = vertex_path.read_bytes()
    mblob = meta_path.read_bytes()
    gblob = guide_path.read_bytes()
    loaded = [a for a in result["assets"] if a.get("load_ok")]
    ok = len(vblob) % 12 == 0 and len(mblob) % 12 == 0
    segments = []
    expected_vertex_byte = 0
    expected_strand_byte = 0
    guide_cursor = 0

    for a in loaded:
        fv = a.get("full_vertex_segment")
        fs = a.get("full_strand_segment")
        if fv is None or fs is None:
            ok = False
            continue
        vseg = vblob[fv["start_byte"]:fv["start_byte"] + fv["byte_size"]]
        mseg = mblob[fs["start_byte"]:fs["start_byte"] + fs["byte_size"]]
        records = list(struct.iter_unpack("<iii", mseg))
        vc = [r[0] for r in records]
        gf = [r[1] for r in records]
        gid = [r[2] for r in records]
        n = a["counts"]["num_vertices"]
        ns = a["counts"]["num_strands"]
        gv = a["counts"]["guide_vertices"]
        gs = a["counts"]["guide_strands"]

        offs_contiguous = (
            fv["start_byte"] == expected_vertex_byte and
            fs["start_byte"] == expected_strand_byte and
            fv["start_index"] == expected_vertex_byte // 12 and
            fs["start_index"] == expected_strand_byte // 12 and
            fv["count"] == n and fs["count"] == ns and
            fv["byte_size"] == n * 12 and fs["byte_size"] == ns * 12
        )
        lengths_ok = len(records) == ns and sum(vc) == n
        guide_count_ok = sum(1 for x in gf if x == 1) == gs
        guide_vertices_ok = sum(x for x, g in zip(vc, gf) if g == 1) == gv
        flags_only_0_1 = all(x in (0, 1) for x in gf)

        mv = memoryview(vseg).cast("f")
        minv = [min(mv[k::3]) for k in range(3)]
        maxv = [max(mv[k::3]) for k in range(3)]
        bounds_ok = all(
            abs(minv[k] - a["bounds_all"]["min"][k]) < 1e-5 and
            abs(maxv[k] - a["bounds_all"]["max"][k]) < 1e-5
            for k in range(3)
        )
        hash_ok = _fnv1a64_bytes(vseg) == a["hash_all"]

        # Rebuild guide vertices from full vertices + strand metadata.
        guide_parts = []
        pos = 0
        for count, flag, _gid in records:
            if flag == 1:
                guide_parts.append(vseg[pos * 12:(pos + count) * 12])
            pos += count
        guide_recon = b"".join(guide_parts)
        guide_seg = gblob[guide_cursor:guide_cursor + gv * 12]
        guide_bytes_ok = guide_recon == guide_seg
        guide_hash_ok = _fnv1a64_bytes(guide_recon) == a["hash_guides"]
        guide_vertices_from_meta_ok = len(guide_recon) == gv * 12
        guide_cursor += gv * 12

        # Group totals recovered from the metadata records vs raw STRANDGROUP rows.
        group_obs = {}
        for count, flag, group in records:
            x = group_obs.setdefault(group, {"strands": 0, "guide_strands": 0,
                                              "vertices": 0, "guide_vertices": 0})
            x["strands"] += 1
            x["vertices"] += count
            if flag == 1:
                x["guide_strands"] += 1
                x["guide_vertices"] += count
        group_rows = {g["group_id"]: g for g in a["strand_groups"]}
        groups_ok = (
            set(group_obs) == set(group_rows) and
            all(
                group_obs[g]["strands"] == group_rows[g]["strands_including_guides"] and
                group_obs[g]["guide_strands"] == group_rows[g]["guide_strands"] and
                group_obs[g]["vertices"] == group_rows[g]["vertices_including_guides"] and
                group_obs[g]["guide_vertices"] == group_rows[g]["guide_vertices"]
                for g in group_obs
            )
        )
        name_to_group = {g["group_id"]: g["group_name"] for g in a["hair_groups_info"]}
        groups = [
            {
                "group_index": group,
                "group_name": name_to_group.get(group),
                "strand_count": group_obs[group]["strands"],
                "guide_strands": group_obs[group]["guide_strands"],
                "vertex_count": group_obs[group]["vertices"],
                "guide_vertices": group_obs[group]["guide_vertices"],
            }
            for group in sorted(group_obs)
        ]

        checks = {
            "vertex_count_matches_raw": n == len(vseg) // 12,
            "bounds_match_raw": bounds_ok,
            "hash_matches_raw": hash_ok,
            "strand_count_matches_raw": ns == len(records),
            "strand_lengths_sum_to_vertex_count": sum(vc) == n,
            "guide_strand_count_matches_raw": guide_count_ok,
            "guide_vertex_count_matches_raw": guide_vertices_ok,
            "guide_flag_values_are_0_or_1": flags_only_0_1,
            "guide_bytes_reconstructed_from_full_match_guide_bin": guide_bytes_ok,
            "guide_hash_matches_raw": guide_hash_ok,
            "group_totals_match_raw_STRANDGROUP": groups_ok,
            "segments_are_contiguous": offs_contiguous,
        }
        ok = ok and all(checks.values())
        segments.append({
            "asset_order": a["asset_order"],
            "groom": a["object_path"].rsplit("/", 1)[-1].split(".")[0],
            "object_path": a["object_path"],
            "vertex_start_index": fv["start_index"],
            "vertex_count": n,
            "vertex_start_byte": fv["start_byte"],
            "vertex_byte_size": fv["byte_size"],
            "strand_start_index": fs["start_index"],
            "strand_count": ns,
            "strand_start_byte": fs["start_byte"],
            "strand_byte_size": fs["byte_size"],
            "guide_strands": gs,
            "guide_vertices": gv,
            "bounds_all": a["bounds_all"],
            "bounds_guides": a["bounds_guides"],
            "hash_all": a["hash_all"],
            "hash_guides": a["hash_guides"],
            "groups": groups,
            "checks": checks,
        })
        expected_vertex_byte += fv["byte_size"]
        expected_strand_byte += fs["byte_size"]

    ok = (
        ok and expected_vertex_byte == len(vblob) and
        expected_strand_byte == len(mblob) and guide_cursor == len(gblob)
    )
    return {
        "vertex_positions": {
            "path": ("port_mounts/" + vertex_path.name) if vertex_path.parent.name == "port_mounts" else str(vertex_path),
            "bytes": len(vblob),
            "float32_triples": len(vblob) // 12,
            "record_bytes": 12,
            "dtype": "little-endian float32",
            "components": ["x", "y", "z"],
            "sha256": hashlib.sha256(vblob).hexdigest(),
            "layout": (
                "flat no-header float32 x,y,z triples; order is segment order "
                "(asset order in raw), then VertexID ascending within each groom. "
                "VertexID order is strand order concatenated."
            ),
        },
        "strand_metadata": {
            "path": ("port_mounts/" + meta_path.name) if meta_path.parent.name == "port_mounts" else str(meta_path),
            "bytes": len(mblob),
            "record_count": len(mblob) // 12,
            "record_bytes": 12,
            "dtype": "little-endian int32[3]",
            "fields": [
                {"offset": 0, "name": "vertex_count", "type": "int32"},
                {"offset": 4, "name": "guide_flag", "type": "int32",
                 "values": "0 = ordinary strand, 1 = guide strand (Strand::Guide == 1)"},
                {"offset": 8, "name": "group_index", "type": "int32",
                 "values": "raw Strand::GroupID; matches groups[].group_index"},
            ],
            "sha256": hashlib.sha256(mblob).hexdigest(),
            "layout": (
                "flat no-header array of 12-byte records. Record i matches strand "
                "strand_start_index+i of its groom. The first vertex of strand i "
                "is vertex_start_index + sum(vertex_count of earlier strands)."
            ),
        },
        "segments": segments,
        "verified": bool(ok),
        "verification_scope": (
            "Re-read both binary files; per-groom vertex bounds and FNV-1a match "
            "raw BOUNDS_ALL/HASH_ALL; strand lengths sum to NumVertices; guide "
            "counts/lengths match; guide vertices reconstructed from the full "
            "file equal the earlier guide binary; group totals match STRANDGROUP."
        ),
    }


def make_strand_manifest(j):
    fb = j["full_strand_bundle"]
    return {
        "schema": "foreplay.persona.groom-strand-bundle.v1",
        "generated_utc": j["generated_utc"],
        "engine": j["engine"],
        "vertex_positions": fb["vertex_positions"],
        "strand_metadata": fb["strand_metadata"],
        "guide_vertices_file": {
            "path": j["guide_binary"]["path"],
            "bytes": j["guide_binary"]["bytes"],
            "sha256": j["guide_binary"]["sha256"],
            "float32_triples": j["guide_binary"]["float32_triples"],
            "note": "guide-only subset; equal to guide_flag==1 vertices from the full bundle",
        },
        "order": (
            "groom order is grooms[] order (same as raw asset order); within a "
            "groom, strand records and their vertices are in ascending strand id "
            "(FHairDescription Strand order); within a strand, vertex order."
        ),
        "grooms": fb["segments"],
        "verified": fb["verified"],
        "verification_scope": fb["verification_scope"],
        "hash_algorithm": (
            "FNV-1a 64-bit over raw little-endian float32 xyz bytes; hash_all and "
            "hash_guides are per-groom checksums of vertex file slices, not "
            "cryptographic. File sha256 covers the whole binary."
        ),
    }


def build_json(raw_path: Path, guide_path: Path, vertex_path: Path = None, meta_path: Path = None):
    result = parse_raw(raw_path)
    result["generated_utc"] = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    result["schema"] = "foreplay.persona.mhpkg-groom-cpp-probe.v1"
    result["hash"] = {"algorithm": HASH_DESCRIPTION}
    result["source"] = {
        "raw": str(raw_path.relative_to(ROOT)) if raw_path.is_relative_to(ROOT) else str(raw_path),
        "commandlet": "GroomCppProbe",
        "api": [
            "UGroomAsset::LoadHairDescription(EHairDescriptionType::Source)",
            "FHairDescription::GetNumStrands / GetNumVertices",
            "FHairDescription::VertexAttributes().GetAttributesRef<FVector3f>(HairAttribute::Vertex::Position)",
            "FHairDescription::StrandAttributes().GetAttributesRef<int>(HairAttribute::Strand::VertexCount)",
            "FHairDescription::StrandAttributes().GetAttributesRef<int>(HairAttribute::Strand::Guide)",
            "FHairDescription::StrandAttributes().GetAttributesRef<int>(HairAttribute::Strand::GroupID)",
            "UGroomAsset::GetHairGroupsInfo()",
            "UGroomAsset::GetHairDescriptionGroups()",
            "UGroomAsset::GetHairGroupsPlatformData().Num()",
        ],
    }
    result["guide_binary"] = verify_guide_binary(result, guide_path)
    if vertex_path is not None and meta_path is not None:
        result["full_strand_bundle"] = verify_full_strand_bundle(
            result, vertex_path, meta_path, guide_path
        )
    # Keep the measured list in the JSON; guidebin is a legacy scalar parse from the raw file.
    result["build"] = {
        "target": "mc_tinaEditor Mac Development",
        "module": "GroomCppProbe",
        "build_result": "Succeeded",
        "run_note": (
            "UnrealEditor-Cmd exited 1 after the commandlet printed DONE 1; the "
            "commandlet result itself was 0. This is the engine's warning/error "
            "summary exit path, not a missing result."
        ),
        "load_order_note": (
            "Assets were supplied in the order Hair_M_UpdoDutchBraid, "
            "Hair_L_HighPonytail, G_Hair_F_Ponytail_MessyWavy_01. With the "
            "original manifest order (Hair_L_HighPonytail first), the first "
            "LoadObject returned null and FPackageName::DoesPackageExist was 0 "
            "although the file existed; after one other groom loaded, the same "
            "path loaded normally. The cause was not established. The same "
            "first-attempt false result was reproduced with Python load_asset "
            "and with the module removed; a real-content project copy did not "
            "change it. The order above is the validated working order."
        ),
    }
    return result


def render_txt(j):
    a = j["aggregate"]
    lines = []
    lines.append("MC Tina groom C++ HairDescription probe")
    lines.append("engine: %s" % j.get("engine"))
    lines.append("schema: %s" % j["schema"])
    lines.append("api: %s" % "; ".join(j["source"]["api"][:2]))
    lines.append("")
    lines.append("groom                              desc_strands  guide_strands  desc_vertices  guide_vertices  meta_NumCurves  meta_NumGuides")
    for g in j["assets"]:
        if not g.get("load_ok"):
            lines.append("%-34s LOAD FAILED" % g["package_path"].rsplit("/", 1)[-1])
            continue
        c = g["counts"]
        m = g["hair_groups_info_totals"]
        name = g["object_path"].rsplit("/", 1)[-1].split(".")[0]
        lines.append("%-34s %13d %14d %14d %15d %14d %14d" % (
            name, c["num_strands"], c["guide_strands"], c["num_vertices"],
            c["guide_vertices"], m["num_curves"], m["num_guides"]))
    lines.append("")
    lines.append("TOTAL desc_strands=%d guide_strands=%d desc_vertices=%d guide_vertices=%d meta_NumCurves=%d meta_NumGuides=%d meta_NumCurveVertices=%d meta_NumGuideVertices=%d" % (
        a["num_strands"], a["guide_strands"], a["num_vertices"], a["guide_vertices"],
        a["hair_groups_info_num_curves"], a["hair_groups_info_num_guides"],
        a["hair_groups_info_num_curve_vertices"], a["hair_groups_info_num_guide_vertices"]))
    lines.append("non-guide source vertices=%d; non-guide strands=%d; builder one-extra-point-per-non-guide-curve delta=%d" % (
        a["non_guide_vertices"], a["non_guide_strands"],
        a["hair_groups_info_num_curve_vertices"] - a["non_guide_vertices"]))
    lines.append("")
    for g in j["assets"]:
        if not g.get("load_ok"):
            continue
        name = g["object_path"].rsplit("/", 1)[-1].split(".")[0]
        lines.append(name)
        lines.append("  desc valid: %s   attributes_valid: %s" % (
            g["description"].get("valid"), g["attributes_valid"]))
        lines.append("  all bounds:    min %s  max %s" % (g["bounds_all"]["min"], g["bounds_all"]["max"]))
        lines.append("  guide bounds:  min %s  max %s" % (g["bounds_guides"]["min"], g["bounds_guides"]["max"]))
        lines.append("  hash_all   %s" % g["hash_all"])
        lines.append("  hash_guides %s" % g["hash_guides"])
        lines.append("  first sample all: %s  guide: %s" % (
            g["samples_all"][0]["position"] if g["samples_all"] else None,
            g["samples_guides"][0]["position"] if g["samples_guides"] else None))
        lines.append("  platform_groups=%s  description_groups=%s" % (
            g.get("platform_groups_count"), g.get("hair_description_groups", {}).get("count")))
        for sg in g["strand_groups"]:
            lines.append("  strandgroup %s: strands=%d (guides %d, non-guide %d) verts=%d (guide %d)" % (
                sg["group_id"], sg["strands_including_guides"], sg["guide_strands"],
                sg["non_guide_strands"], sg["vertices_including_guides"], sg["guide_vertices"]))
        lines.append("")
    gb = j["guide_binary"]
    lines.append("guide binary: %s (%d bytes, %d float triples, verified=%s)" % (
        gb["path"], gb["bytes"], gb["float32_triples"], gb["verified_against_raw"]))
    for s in gb["segments"]:
        lines.append("  %-32s offset=%d verts=%d bytes=%d bounds_match=%s hash=%s" % (
            s["groom"], s["offset_bytes"], s["guide_vertex_count"], s["bytes"],
            s["bounds_matches_raw"], s["fnv1a64"]))
    lines.append("")
    fb = j.get("full_strand_bundle")
    if fb:
        vp = fb["vertex_positions"]
        sm = fb["strand_metadata"]
        lines.append("full strand bundle: verified=%s" % fb["verified"])
        lines.append("  vertices: %s (%d bytes, %d float triples, sha256=%s)" % (
            vp["path"], vp["bytes"], vp["float32_triples"], vp["sha256"]))
        lines.append("  strand meta: %s (%d records, %d bytes, sha256=%s)" % (
            sm["path"], sm["record_count"], sm["bytes"], sm["sha256"]))
        lines.append("  strand meta record fields: [0] int32 vertex_count, [4] int32 guide_flag, [8] int32 group_index")
        for s in fb["segments"]:
            lines.append("  %-32s vertex_start=%d vertices=%d vertex_byte=%d strand_start=%d strands=%d strand_byte=%d guides=%d guide_vertices=%d" % (
                s["groom"], s["vertex_start_index"], s["vertex_count"], s["vertex_start_byte"],
                s["strand_start_index"], s["strand_count"], s["strand_start_byte"],
                s["guide_strands"], s["guide_vertices"]))
        lines.append("")
    lines.append(j["build"]["run_note"])
    lines.append(j["build"]["load_order_note"])
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=ROOT / "port_mounts/persona-mc-tina-groom-cpp-raw.txt")
    ap.add_argument("--guides", type=Path, default=ROOT / "port_mounts/persona-mc-tina-groom-cpp-guides.bin")
    ap.add_argument("--full-vertices", type=Path, default=ROOT / "port_mounts/persona-mc-tina-groom-cpp-strand-vertices.bin")
    ap.add_argument("--strand-meta", type=Path, default=ROOT / "port_mounts/persona-mc-tina-groom-cpp-strand-meta.bin")
    ap.add_argument("--json", type=Path, default=ROOT / "port_mounts/persona-mc-tina-groom-cpp.json")
    ap.add_argument("--txt", type=Path, default=ROOT / "port_mounts/persona-mc-tina-groom-cpp.txt")
    ap.add_argument("--manifest", type=Path, default=ROOT / "port_mounts/persona-mc-tina-groom-cpp-strand-manifest.json")
    args = ap.parse_args()

    j = build_json(args.raw, args.guides, args.full_vertices, args.strand_meta)
    manifest_rel = str(args.manifest.relative_to(ROOT)) if args.manifest.is_relative_to(ROOT) else str(args.manifest)
    j["full_strand_bundle"]["manifest"] = manifest_rel
    args.json.write_text(json.dumps(j, indent=2) + "\n")
    args.txt.write_text(render_txt(j))
    args.manifest.write_text(json.dumps(make_strand_manifest(j), indent=2) + "\n")
    print("wrote %s, %s, and %s" % (args.json, args.txt, args.manifest))
    print("aggregate:", json.dumps(j["aggregate"], sort_keys=True))
    print("guide_binary.verified_against_raw:", j["guide_binary"]["verified_against_raw"])
    print("full_strand_bundle.verified:", j["full_strand_bundle"]["verified"])


if __name__ == "__main__":
    main()
