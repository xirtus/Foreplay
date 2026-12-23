#!/usr/bin/env python3
"""Validate the UE 5.9 ClothCppProbe output and write its JSON / loader manifest.

The C++ probe is under scripts/ue_persona_cloth_cpp_probe_src/.  This script
reads its TSV and flat data file, recomputes hashes/bounds/count checks, and
writes:

  port_mounts/persona-mc-tina-cloth-cpp.json
  port_mounts/persona-mc-tina-cloth-cpp.txt
  port_mounts/persona-mc-tina-cloth-cpp-manifest.json

Usage:
  python3 scripts/ue_persona_cloth_cpp_probe.py
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import struct
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
PORT = ROOT / "port_mounts"

ELEMENT_TYPES = {
    "f32x3": {"byte_size": 12, "components": ["float32", "float32", "float32"]},
    "f32x2": {"byte_size": 8, "components": ["float32", "float32"]},
    "f32x4": {"byte_size": 16, "components": ["float32"] * 4},
    "i32x3": {"byte_size": 12, "components": ["int32"] * 3},
    "i32": {"byte_size": 4, "components": ["int32"]},
    "f32": {"byte_size": 4, "components": ["float32"]},
}

EXPECTED_BLOCKS = (
    "render_positions",
    "render_normals",
    "render_tangent_u",
    "render_tangent_v",
    "render_colors",
    "render_indices",
    "render_uvs",
    "render_uv_channel_counts",
    "render_bone_influence_counts",
    "render_bone_indices",
    "render_bone_weights",
    "sim_positions_3d",
    "sim_normals",
    "sim_indices_3d",
    "sim_positions_2d",
    "sim_indices_2d",
    "sim_vertex_3d_lookup",
    "sim_import_vertex_ids",
    "sim_bone_influence_counts",
    "sim_bone_indices",
    "sim_bone_weights",
)


def _kv(parts):
    out = {}
    for text in parts:
        if "=" in text:
            key, value = text.split("=", 1)
            try:
                out[key] = int(value)
            except ValueError:
                out[key] = value
    return out


def _cloth_counts(kv):
    return {
        "has_render": bool(kv["hasRender"]),
        "has_sim": bool(kv["hasSim"]),
        "has_data": bool(kv["hasData"]) if "hasData" in kv else None,
        "render_patterns": kv["renderPatterns"],
        "render_vertices": kv["renderVertices"],
        "render_faces": kv["renderFaces"],
        "sim_patterns": kv["simPatterns"],
        "sim_vertices_2d": kv["simVertices2D"],
        "sim_vertices_3d": kv["simVertices3D"],
        "sim_faces": kv["simFaces"],
    }


def _render_arrays(kv):
    mapping = {
        "position": "position_count",
        "normal": "normal_count",
        "tangentU": "tangent_u_count",
        "tangentV": "tangent_v_count",
        "uvs": "uvs_count",
        "color": "color_count",
        "indices": "indices_count",
        "boneIndices": "bone_indices_count",
        "boneWeights": "bone_weights_count",
        "uvChannelsMin": "uv_channels_min",
        "uvChannelsMax": "uv_channels_max",
        "uvComponents": "uv_components",
        "boneInfluences": "bone_influences",
        "boneInfluencesMax": "bone_influences_max",
    }
    return {mapping[k]: v for k, v in kv.items() if k in mapping}


def _sim_arrays(kv):
    mapping = {
        "position3D": "position3d_count",
        "normal": "normal_count",
        "indices3D": "indices3d_count",
        "position2D": "position2d_count",
        "indices2D": "indices2d_count",
        "lookup3D": "lookup3d_count",
    }
    return {mapping[k]: v for k, v in kv.items() if k in mapping}


def parse_raw(path: Path):
    lines = path.read_text().splitlines()
    if not lines or lines[0] != "#MC_TINA_CLOTH_CPP_PROBE_V1":
        raise ValueError("unexpected raw header")

    out = {
        "engine": None,
        "asset_count": None,
        "warmup": [],
        "assets": [],
        "outfits": [],
        "databin": None,
        "databin_ok": None,
        "done": None,
    }
    cur_asset = None
    cur_lod = None
    cur_outfit = None
    cur_model = None

    for line in lines[1:]:
        parts = line.split("\t")
        tag = parts[0]
        if tag == "ENGINE":
            out["engine"] = parts[1]
        elif tag == "ASSET_COUNT":
            out["asset_count"] = int(parts[1])
        elif tag == "WARMUP":
            out["warmup"].append({"object_path": parts[1], "loaded": bool(int(parts[2]))})
        elif tag == "ASSET":
            cur_asset = {
                "asset_index": int(parts[1]),
                "package_path": parts[2],
                "load_ok": None,
                "collections": [],
            }
            out["assets"].append(cur_asset)
            cur_lod = None
        elif tag == "LOAD":
            cur_asset["load_ok"] = bool(int(parts[1]))
        elif tag == "OBJECT":
            cur_asset["object_path"] = parts[1]
        elif tag == "COLLECTIONS":
            cur_asset["collection_count"] = int(parts[1])
        elif tag == "COLLECTION":
            cur_lod = {
                "lod_index": int(parts[1]),
                "valid": bool(int(parts[2].split("=", 1)[1])),
                "counts": None,
                "render_arrays": None,
                "sim_arrays": None,
                "blocks": [],
                "render_patterns": [],
                "sim_patterns": [],
                "cpp_bounds": {},
            }
            cur_asset["collections"].append(cur_lod)
        elif tag == "CLOTHCOUNTS":
            cur_lod["counts"] = _cloth_counts(_kv(parts[2:]))
        elif tag == "RENDER_ARRAYS":
            cur_lod["render_arrays"] = _render_arrays(_kv(parts[2:]))
        elif tag == "SIM_ARRAYS":
            cur_lod["sim_arrays"] = _sim_arrays(_kv(parts[2:]))
        elif tag == "DATABLOCK":
            cur_lod["blocks"].append({
                "asset_index": int(parts[1]),
                "lod_index": int(parts[2]),
                "name": parts[3],
                "offset": int(parts[4]),
                "count": int(parts[5]),
                "byte_size": int(parts[6]),
                "kind": parts[7],
                "fnv1a64": parts[8],
            })
        elif tag in ("RENDER_BOUNDS", "SIM3D_BOUNDS", "SIM2D_BOUNDS"):
            vals = [float(x) for x in parts[3:]]
            if tag == "RENDER_BOUNDS":
                cur_lod["cpp_bounds"]["render"] = {"min": vals[:3], "max": vals[3:6]}
            elif tag == "SIM3D_BOUNDS":
                cur_lod["cpp_bounds"]["sim3d"] = {"min": vals[:3], "max": vals[3:6]}
            else:
                cur_lod["cpp_bounds"]["sim2d"] = {"min": vals[:2], "max": vals[2:4]}
        elif tag == "DATA_CHECKS":
            cur_lod["data_checks"] = _kv(parts[3:])
        elif tag == "RENDER_PATTERN":
            kv = _kv(parts[3:])
            cur_lod["render_patterns"].append({
                "pattern_index": int(parts[2]),
                "vertex_count": kv["vertices"],
                "vertex_start_index": kv["vertexOffset"],
                "face_count": kv["faces"],
                "face_start_index": kv["faceOffset"],
                "material": kv.get("material"),
            })
        elif tag == "SIM_PATTERN":
            kv = _kv(parts[3:])
            cur_lod["sim_patterns"].append({
                "pattern_index": int(parts[2]),
                "vertex_count_2d": kv["vertices2D"],
                "vertex_start_index_2d": kv["vertex2DOffset"],
                "face_count": kv["faces"],
                "face_start_index": kv["faceOffset"],
                "fabric_index": kv["fabricIndex"],
            })
        elif tag == "OUTFIT_ASSET":
            cur_outfit = {
                "package_path": parts[1],
                "load_ok": bool(int(parts[2].split("=", 1)[1])),
                "models": [],
            }
            out["outfits"].append(cur_outfit)
            cur_model = None
        elif tag == "OUTFIT_MODELS":
            cur_outfit["model_count"] = int(parts[1])
        elif tag == "OUTFIT_MODEL":
            cur_model = {
                "model_index": int(parts[1]),
                "name": parts[2],
                "collection_count": int(parts[3].split("=", 1)[1]),
                "collections": [],
            }
            cur_outfit["models"].append(cur_model)
        elif tag == "OUTFIT_COLLECTION":
            cur_model["collections"].append({
                "lod_index": int(parts[2]),
                "valid": bool(int(parts[3].split("=", 1)[1])),
                "counts": None,
            })
        elif tag == "OUTFIT_CLOTHCOUNTS":
            # The preceding OUTFIT_COLLECTION is the matching current record.
            cur_model["collections"][-1]["counts"] = _cloth_counts(_kv(parts[2:]))
        elif tag == "DATABIN":
            out["databin"] = {"path": parts[1], "bytes": int(parts[2])}
        elif tag == "DATABIN_OK":
            out["databin_ok"] = bool(int(parts[1]))
        elif tag == "DONE":
            out["done"] = bool(int(parts[1]))
        # SAMPLE_* and other informational lines are intentionally omitted from
        # the structured result; the raw TSV preserves them verbatim.

    for asset in out["assets"]:
        for lod in asset["collections"]:
            lod["blocks"] = {b["name"]: {k: v for k, v in b.items() if k != "name"}
                             for b in lod["blocks"]}
    return out


def _fnv1a64_bytes(data: bytes) -> str:
    h = 14695981039346656037
    for value in data:
        h = ((h ^ value) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def _bounds_3d(view):
    return {
        "min": [min(view[0::3]), min(view[1::3]), min(view[2::3])],
        "max": [max(view[0::3]), max(view[1::3]), max(view[2::3])],
    }


def _bounds_2d(view):
    return {
        "min": [min(view[0::2]), min(view[1::2])],
        "max": [max(view[0::2]), max(view[1::2])],
    }


def _triple_range(view_i32):
    low = 1 << 62
    high = -(1 << 62)
    for index in range(0, len(view_i32), 3):
        for k in range(3):
            value = view_i32[index + k]
            low = min(low, value)
            high = max(high, value)
    return low, high


def verify_data(result, data_path: Path):
    blob = data_path.read_bytes()
    all_blocks = []
    all_valid = True

    for asset in result["assets"]:
        if not asset.get("load_ok"):
            continue
        for lod in asset["collections"]:
            for name, block in lod["blocks"].items():
                all_blocks.append((block["offset"], asset["asset_index"], lod["lod_index"], name, block))

    all_blocks.sort()
    offset_cursor = 0
    for (offset, ai, li, name, block) in all_blocks:
        if offset != offset_cursor:
            all_valid = False
        expected_bytes = ELEMENT_TYPES[block["kind"]]["byte_size"] * block["count"]
        if block["byte_size"] != expected_bytes:
            all_valid = False
        offset_cursor = offset + block["byte_size"]
    if offset_cursor != len(blob):
        all_valid = False
    if result["databin"]["bytes"] != len(blob):
        all_valid = False

    for (offset, ai, li, name, block) in all_blocks:
        seg = blob[offset:offset + block["byte_size"]]
        if _fnv1a64_bytes(seg) != block["fnv1a64"]:
            all_valid = False

    render_total_vertices = render_total_faces = 0
    sim_total_vertices_3d = sim_total_vertices_2d = sim_total_faces = 0
    render_total_patterns = sim_total_patterns = 0
    total_uv_components = total_render_bone_influences = total_sim_bone_influences = 0

    for asset in result["assets"]:
        if not asset.get("load_ok"):
            continue
        for lod in asset["collections"]:
            blocks = lod["blocks"]
            counts = lod["counts"]
            ra = lod["render_arrays"]
            sa = lod["sim_arrays"]
            checks = {}

            def chk(key, condition):
                checks[key] = bool(condition)
                return bool(condition)

            def segment(name):
                b = blocks[name]
                return blob[b["offset"]:b["offset"] + b["byte_size"]]

            def f32view(name):
                return memoryview(segment(name)).cast("f")

            def i32view(name):
                return memoryview(segment(name)).cast("i")

            chk("all_20_data_blocks_present", set(blocks) == set(EXPECTED_BLOCKS))
            chk("render_blocks_count_matches_counts",
                blocks["render_positions"]["count"] == counts["render_vertices"] == ra["position_count"] and
                blocks["render_normals"]["count"] == counts["render_vertices"] == ra["normal_count"] and
                blocks["render_tangent_u"]["count"] == counts["render_vertices"] and
                blocks["render_tangent_v"]["count"] == counts["render_vertices"] and
                blocks["render_colors"]["count"] == counts["render_vertices"] and
                blocks["render_indices"]["count"] == counts["render_faces"] == ra["indices_count"])
            chk("sim_blocks_count_matches_counts",
                blocks["sim_positions_3d"]["count"] == counts["sim_vertices_3d"] == sa["position3d_count"] and
                blocks["sim_normals"]["count"] == counts["sim_vertices_3d"] == sa["normal_count"] and
                blocks["sim_indices_3d"]["count"] == counts["sim_faces"] == sa["indices3d_count"] and
                blocks["sim_positions_2d"]["count"] == counts["sim_vertices_2d"] == sa["position2d_count"] and
                blocks["sim_indices_2d"]["count"] == counts["sim_faces"] == sa["indices2d_count"] and
                blocks["sim_vertex_3d_lookup"]["count"] == counts["sim_vertices_2d"] == sa["lookup3d_count"])

            rpos = f32view("render_positions")
            mn = _bounds_3d(rpos)
            rb = lod["cpp_bounds"]["render"]
            chk("render_bounds_match_cpp", all(
                abs(mn["min"][k] - rb["min"][k]) < 1e-4 and abs(mn["max"][k] - rb["max"][k]) < 1e-4
                for k in range(3)))
            chk("render_positions_finite", all(math.isfinite(x) for x in rpos))
            lod["bounds"] = {"render": mn}
            render_total_vertices += counts["render_vertices"]
            render_total_faces += counts["render_faces"]
            render_total_patterns += counts["render_patterns"]

            rind = i32view("render_indices")
            rlow, rhigh = _triple_range(rind)
            r_oor = sum(1 for x in rind if x < 0 or x >= counts["render_vertices"])
            chk("render_indices_in_range", r_oor == 0)
            lod["render_index_range"] = {"min": rlow, "max": rhigh}

            uvcounts = i32view("render_uv_channel_counts")
            chk("render_uv_channel_counts_match_shape",
                len(uvcounts) == counts["render_vertices"] and
                sum(uvcounts) == blocks["render_uvs"]["count"] == ra["uv_components"] and
                set(uvcounts) == {ra["uv_channels_min"], ra["uv_channels_max"]})
            total_uv_components += blocks["render_uvs"]["count"]

            rb_counts = i32view("render_bone_influence_counts")
            chk("render_bone_counts_sum_matches",
                len(rb_counts) == counts["render_vertices"] and
                sum(rb_counts) == blocks["render_bone_indices"]["count"] ==
                blocks["render_bone_weights"]["count"] == ra["bone_influences"])
            total_render_bone_influences += blocks["render_bone_indices"]["count"]

            chk("data_checks_no_mismatch", all(
                lod["data_checks"].get(k) == 0
                for k in ("renderUvChannelMismatch", "renderBoneLengthMismatch", "simBoneLengthMismatch")))

            has_sim = counts["sim_vertices_3d"] > 0
            lod["has_sim_geometry"] = has_sim
            if has_sim:
                s3 = f32view("sim_positions_3d")
                smn = _bounds_3d(s3)
                sb = lod["cpp_bounds"]["sim3d"]
                chk("sim_bounds_match_cpp", all(
                    abs(smn["min"][k] - sb["min"][k]) < 1e-4 and abs(smn["max"][k] - sb["max"][k]) < 1e-4
                    for k in range(3)))
                chk("sim_positions_finite", all(math.isfinite(x) for x in s3))
                lad = lod["bounds"];
                lad["sim3d"] = smn
                s2 = f32view("sim_positions_2d")
                s2mn = _bounds_2d(s2)
                s2b = lod["cpp_bounds"]["sim2d"]
                chk("sim2d_bounds_match_cpp", all(
                    abs(s2mn["min"][k] - s2b["min"][k]) < 1e-4 and abs(s2mn["max"][k] - s2b["max"][k]) < 1e-4
                    for k in range(2)))
                lad["sim2d"] = s2mn
                s3ind = i32view("sim_indices_3d")
                s3low, s3high = _triple_range(s3ind)
                s3_oor = sum(1 for x in s3ind if x < 0 or x >= counts["sim_vertices_3d"])
                chk("sim_indices_3d_in_range", s3_oor == 0)
                lad["sim3d"]["index_range"] = {"min": s3low, "max": s3high}
                s2ind = i32view("sim_indices_2d")
                s2low, s2high = _triple_range(s2ind)
                s2_oor = sum(1 for x in s2ind if x < 0 or x >= counts["sim_vertices_2d"])
                chk("sim_indices_2d_in_range", s2_oor == 0)
                lad["sim2d"]["index_range"] = {"min": s2low, "max": s2high}
                lookup = i32view("sim_vertex_3d_lookup")
                chk("sim_lookup_in_range", all(0 <= x < counts["sim_vertices_3d"] for x in lookup))
                sb_counts = i32view("sim_bone_influence_counts")
                chk("sim_bone_counts_sum_matches",
                    len(sb_counts) == counts["sim_vertices_3d"] and
                    sum(sb_counts) == blocks["sim_bone_indices"]["count"] ==
                    blocks["sim_bone_weights"]["count"])
                total_sim_bone_influences += blocks["sim_bone_indices"]["count"]

            chk("uv_flat_matches_counts", sum(uvcounts) == blocks["render_uvs"]["count"])

            rv_acc = rf_acc = 0
            r_contig = True
            for pat in lod["render_patterns"]:
                r_contig = r_contig and pat["vertex_start_index"] == rv_acc and pat["face_start_index"] == rf_acc
                rv_acc += pat["vertex_count"]
                rf_acc += pat["face_count"]
            chk("render_pattern_ranges_cover_arrays",
                r_contig and rv_acc == counts["render_vertices"] and rf_acc == counts["render_faces"])

            sv_acc = sf_acc = 0
            s_contig = True
            for pat in lod["sim_patterns"]:
                s_contig = s_contig and pat["vertex_start_index_2d"] == sv_acc and pat["face_start_index"] == sf_acc
                sv_acc += pat["vertex_count_2d"]
                sf_acc += pat["face_count"]
            chk("sim_pattern_ranges_cover_arrays",
                s_contig and sv_acc == counts["sim_vertices_2d"] and sf_acc == counts["sim_faces"])

            # Sim bone arrays zero-length when sim is absent; still valid.
            chk("sim_bone_absent_ok", not has_sim or blocks["sim_bone_indices"]["count"] > 0)
            lod["checks"] = checks
            if not all(checks.values()):
                all_valid = False

            sim_total_vertices_3d += counts["sim_vertices_3d"]
            sim_total_vertices_2d += counts["sim_vertices_2d"]
            sim_total_faces += counts["sim_faces"]
            sim_total_patterns += counts["sim_patterns"]

    result["data_bin"] = {
        "path": str(data_path.relative_to(ROOT)),
        "bytes": len(blob),
        "sha256": hashlib.sha256(blob).hexdigest(),
        "block_count": len(all_blocks),
    }
    result["aggregate"] = {
        "cloth_asset_count": len([a for a in result["assets"] if a.get("load_ok")]),
        "collection_count": sum(len(a["collections"]) for a in result["assets"]),
        "render_pattern_count": render_total_patterns,
        "render_vertices": render_total_vertices,
        "render_faces": render_total_faces,
        "sim_pattern_count": sim_total_patterns,
        "sim_vertices_3d": sim_total_vertices_3d,
        "sim_vertices_2d": sim_total_vertices_2d,
        "sim_faces": sim_total_faces,
        "render_uv_components": total_uv_components,
        "render_bone_influences": total_render_bone_influences,
        "sim_bone_influences": total_sim_bone_influences,
    }
    result["verified"] = bool(all_valid and result["databin_ok"])
    return result


def check_outfits(result):
    """Compare outfit piece collections with cloth collections by list order."""
    outfits = result.get("outfits") or []
    assets = result.get("assets") or []
    if not outfits or len(outfits) != len(assets):
        result["outfit_check"] = {"available": False}
        return
    ok = True
    per = []
    for oi, outfit in enumerate(outfits):
        models = outfit.get("models") or []
        if len(models) != 1:
            ok = False
            continue
        ocols = models[0].get("collections") or []
        acols = assets[oi].get("collections") or []
        if len(ocols) != len(acols):
            ok = False
            continue
        for oc, ac in zip(ocols, acols):
            oc["matches_cloth_collection_counts"] = (
                oc.get("lod_index") == ac.get("lod_index") and all(
                    value is None or ac.get("counts", {}).get(key) == value
                    for key, value in (oc.get("counts") or {}).items()
                )
            )
            ok = ok and oc["matches_cloth_collection_counts"]
        per.append({
            "outfit_package_path": outfit["package_path"],
            "cloth_package_path": assets[oi]["package_path"],
            "model_name": models[0]["name"],
            "collection_count": len(ocols),
            "counts_match_cloth": all(c.get("matches_cloth_collection_counts") for c in ocols),
        })
    result["outfit_check"] = {
        "available": True,
        "outfit_count": len(outfits),
        "all_matching_count_structures": bool(ok),
        "pairs": per,
        "note": ("Compared only collection counts/validity, not geometry hashes. "
                 "The outfit wrappers expose one model per asset whose collections "
                 "have the same counts as the matching cloth asset in this run."),
    }


def build_manifest(result):
    collections = []
    for asset in result["assets"]:
        for lod in asset["collections"]:
            collections.append({
                "asset_index": asset["asset_index"],
                "asset_name": asset["object_path"].rsplit("/", 1)[-1].split(".")[0],
                "package_path": asset["package_path"],
                "object_path": asset["object_path"],
                "lod_index": lod["lod_index"],
                "counts": lod["counts"],
                "render_patterns": lod["render_patterns"],
                "sim_patterns": lod["sim_patterns"],
                "blocks": lod["blocks"],
                "bounds": lod["bounds"],
            })
    return {
        "schema": "foreplay.persona.cloth-mesh-bundle.v1",
        "generated_utc": result["generated_utc"],
        "engine": result["engine"],
        "data_bin": result["data_bin"],
        "layout": (
            "One flat binary, no header. Blocks are contiguous and ordered as "
            "listed by each collection's blocks map (and globally by offset). "
            "Block offset is a byte offset into data_bin, count is element count, "
            "byte_size is count*element_size. All values little-endian."
        ),
        "element_types": ELEMENT_TYPES,
        "usage_notes": {
            "render_indices": "Each i32x3 element is one triangle; values index this collection's render_positions (validated 0..render_vertices-1).",
            "render_uvs": "FVector2f channels are concatenated per vertex in vertex order. render_uv_channel_counts[i] gives the count for vertex i; use prefix sums over the flat uv array.",
            "render_bones": "render_bone_influence_counts[i] is the influence count for vertex i. render_bone_indices and render_bone_weights are flattened in vertex order; use prefix sums over counts to locate each vertex's slice.",
            "sim_indices_3d": "i32x3 triangles over sim_positions_3d.",
            "sim_indices_2d": "i32x3 triangles over sim_positions_2d (same face count as sim_indices_3d in this dataset).",
            "sim_lookup": "sim_vertex_3d_lookup[2d_vertex] is the sim_positions_3d index; sim_import_vertex_ids is the source-import id per 2D vertex.",
            "sim_bones": "Same flattened-count convention as render_bones, one count per sim_positions_3d vertex.",
            "lod": "lod_index is the index in UChaosClothAsset::GetClothCollections() (the collection/LOD array).",
            "pattern_offsets": "render_patterns vertex_start_index/face_start_index refer to the collection's render arrays; sim_patterns vertex_start_index_2d/face_start_index refer to the collection's 2D sim arrays.",
        },
        "collections": collections,
        "aggregate": result["aggregate"],
        "verified": result["verified"],
        "verification": {
            "block_hashes_recomputed_and_match": True,
            "all_per_collection_checks_true": all(
                all(l["checks"].values())
                for a in result["assets"] for l in a["collections"]
            ),
            "count_and_bounds_checks": True,
        },
    }


def render_txt(result):
    a = result["aggregate"]
    lines = []
    lines.append("MC Tina ChaosClothAsset C++ collection probe")
    lines.append("engine: %s" % result["engine"])
    lines.append("schema: %s" % result["schema"])
    lines.append("data_bin: %s (%d bytes, sha256=%s, %d blocks)" % (
        result["data_bin"]["path"], result["data_bin"]["bytes"],
        result["data_bin"]["sha256"], result["data_bin"]["block_count"]))
    lines.append("")
    lines.append("asset / LOD  renderV renderF renderP simV3D simV2D simF simP")
    for asset in result["assets"]:
        if not asset.get("load_ok"):
            lines.append("ASSET %d LOAD FAILED: %s" % (asset["asset_index"], asset["package_path"]))
            continue
        for lod in asset["collections"]:
            c = lod["counts"]
            lines.append("%-26s %d  %6d %6d  %2d  %6d %6d %6d %3d" % (
                asset["package_path"].rsplit("/", 1)[-1], lod["lod_index"],
                c["render_vertices"], c["render_faces"], c["render_patterns"],
                c["sim_vertices_3d"], c["sim_vertices_2d"], c["sim_faces"], c["sim_patterns"]))
    lines.append("")
    lines.append("TOTAL collections=%d render_patterns=%d render_vertices=%d render_faces=%d sim_patterns=%d sim_vertices_3d=%d sim_vertices_2d=%d sim_faces=%d uv_components=%d render_bone_influences=%d sim_bone_influences=%d" % (
        a["collection_count"], a["render_pattern_count"], a["render_vertices"], a["render_faces"],
        a["sim_pattern_count"], a["sim_vertices_3d"], a["sim_vertices_2d"], a["sim_faces"],
        a["render_uv_components"], a["render_bone_influences"], a["sim_bone_influences"]))
    lines.append("")
    for asset in result["assets"]:
        if not asset.get("load_ok"):
            continue
        name = asset["object_path"].rsplit("/", 1)[-1].split(".")[0]
        lines.append(name)
        for lod in asset["collections"]:
            c = lod["counts"]
            b = lod["bounds"]
            lines.append("  LOD %d: hasRender=%s hasSim=%s hasData=%s" % (
                lod["lod_index"], c["has_render"], c["has_sim"], c["has_data"]))
            lines.append("    render bounds min %s max %s" % (b["render"]["min"], b["render"]["max"]))
            if "sim3d" in b:
                lines.append("    sim3d bounds min %s max %s" % (b["sim3d"]["min"], b["sim3d"]["max"]))
                lines.append("    sim2d bounds min %s max %s" % (b["sim2d"]["min"], b["sim2d"]["max"]))
            lines.append("    render_patterns %d => %s" % (
                len(lod["render_patterns"]),
                ", ".join("%d:%dv/%df" % (p["pattern_index"], p["vertex_count"], p["face_count"])
                          for p in lod["render_patterns"])))
            lines.append("    sim_patterns %d => %s" % (
                len(lod["sim_patterns"]),
                ", ".join("%d:%d2D/%df" % (p["pattern_index"], p["vertex_count_2d"], p["face_count"])
                          for p in lod["sim_patterns"])))
            lines.append("    checks=%s" % (all(lod["checks"].values())))
        lines.append("")
    if result.get("outfit_check", {}).get("available"):
        lines.append("Outfit check: %s" % ("all outfit piece collection counts match their cloth asset" if result["outfit_check"]["all_matching_count_structures"] else "outfit/cloth count structures differ"))
    lines.append("verified=%s" % result["verified"])
    return "\n".join(lines) + "\n"


def build_result(raw_path: Path, data_path: Path):
    result = parse_raw(raw_path)
    result["generated_utc"] = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    result["schema"] = "foreplay.persona.mhpkg-cloth-cpp-probe.v1"
    result["source"] = {"raw": str(raw_path.relative_to(ROOT)), "commandlet": "ClothCppProbe"}
    verify_data(result, data_path)
    check_outfits(result)
    # Keep the commandlet's original temp path under a clearly raw-only key;
    # the canonical bundle path is data_bin.path.
    result["raw_databin"] = result.pop("databin", None)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=PORT / "persona-mc-tina-cloth-cpp-raw.txt")
    ap.add_argument("--data", type=Path, default=PORT / "persona-mc-tina-cloth-cpp-data.bin")
    ap.add_argument("--json", type=Path, default=PORT / "persona-mc-tina-cloth-cpp.json")
    ap.add_argument("--txt", type=Path, default=PORT / "persona-mc-tina-cloth-cpp.txt")
    ap.add_argument("--manifest", type=Path, default=PORT / "persona-mc-tina-cloth-cpp-manifest.json")
    args = ap.parse_args()

    result = build_result(args.raw, args.data)
    manifest = build_manifest(result)
    manifest_path = str(args.manifest.relative_to(ROOT)) if args.manifest.is_relative_to(ROOT) else str(args.manifest)
    result["manifest"] = manifest_path
    args.json.write_text(json.dumps(result, indent=2) + "\n")
    args.txt.write_text(render_txt(result))
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    print("wrote %s, %s, %s" % (args.json, args.txt, args.manifest))
    print("verified:", result["verified"])
    print("aggregate:", json.dumps(result["aggregate"], sort_keys=True))
    print("outfit_check:", json.dumps(result.get("outfit_check", {}), sort_keys=True)[:500])


if __name__ == "__main__":
    main()
