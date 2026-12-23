#!/usr/bin/env python3
"""UE 5.9 export probe for MC Tina groom / card / outfit / cloth payloads.

This is the follow-up to ``ue_persona_mhpkg_groom_outfit_probe.py``.  That probe
read authoring metadata through ``get_editor_property``.  This one asks whether
Unreal's export APIs can produce *payload* evidence:

* try AssetExportTask auto-export for GroomAsset / ChaosClothAsset /
  ChaosOutfitAsset over the small textual formats and the mesh formats;
* if a mesh exporter works, export ONE card StaticMesh to a temporary directory,
  parse it, and record counts/bounds/sha256;
* use ``UGroomAsset`` T3D text export (ObjectExporterT3D, SupportedClass=Object)
  to inspect the complete reflected object state, including object fields that
  Python's get_editor_property refuses as protected (outfit Pieces/Bodies);
* read StaticMesh geometry through
  ``get_static_mesh_description(lod_index)`` + ``get_vertex_position(VertexID)``;
* record exact export errors for formats without an exporter.

Only new files are written.  Temporary export files go under
``MHPKG_GROOM_EXPORT_TMP`` (default /tmp/mhpkg_groom_export_probe) and are
deleted after parsing unless MHPKG_GROOM_EXPORT_KEEP_TMP=1.

Environment:
  MHPKG_GROOM_EXPORT_MANIFEST   inspection JSON (default: repo
                               port_mounts/persona-mc-tina-inspection.json)
  MHPKG_GROOM_EXPORT_ASSETS     optional comma/newline package paths; if set,
                               skips manifest discovery (classes inferred on load)
  MHPKG_GROOM_EXPORT_JSON       default port_mounts/persona-mc-tina-groom-export.json
  MHPKG_GROOM_EXPORT_TXT        default port_mounts/persona-mc-tina-groom-export.txt
  MHPKG_GROOM_EXPORT_T3D_TXT    default port_mounts/persona-mc-tina-groom-export-t3d.txt
  MHPKG_GROOM_EXPORT_TMP        default /tmp/mhpkg_groom_export_probe
  MHPKG_GROOM_EXPORT_KEEP_TMP   "1" to keep temp exports for inspection

Example:
  cd /tmp/mc_tina_ue
  MHPKG_GROOM_EXPORT_JSON="$REPO/port_mounts/persona-mc-tina-groom-export.json" \
  MHPKG_GROOM_EXPORT_TXT="$REPO/port_mounts/persona-mc-tina-groom-export.txt" \
  MHPKG_GROOM_EXPORT_T3D_TXT="$REPO/port_mounts/persona-mc-tina-groom-export-t3d.txt" \
  /path/to/UnrealEditor-Cmd /tmp/mc_tina_ue/mc_tina.uproject \
      -run=pythonscript -Script="$REPO/scripts/ue_persona_mhpkg_groom_export_probe.py" \
      -unattended -nullrhi -nop4 -nosplash -stdout -FullStdOutLogOutput \
      -DDC-ForceMemoryCache
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import shutil
import struct
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import unreal

SCHEMA = "foreplay.persona.mhpkg-groom-export-probe.v1"
TARGET_CLASSES = ("GroomAsset", "ChaosOutfitAsset", "ChaosClothAsset")
CLASS_ORDER = {name: index for index, name in enumerate(TARGET_CLASSES)}
MAX_SINGLE_EXPORT_BYTES = 40 * 1024 * 1024

SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parent.parent
DEFAULT_MANIFEST = REPO_ROOT / "port_mounts" / "persona-mc-tina-inspection.json"
DEFAULT_JSON = REPO_ROOT / "port_mounts" / "persona-mc-tina-groom-export.json"
DEFAULT_TXT = REPO_ROOT / "port_mounts" / "persona-mc-tina-groom-export.txt"
DEFAULT_T3D_TXT = REPO_ROOT / "port_mounts" / "persona-mc-tina-groom-export-t3d.txt"
DEFAULT_TMP = Path("/tmp/mhpkg_groom_export_probe")


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def exc_text(exc):
    return "%s: %s" % (type(exc).__name__, exc)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def disk_snapshot():
    try:
        usage = shutil.disk_usage("/tmp")
        return {"total": usage.total, "used": usage.used, "free": usage.free}
    except Exception as exc:
        return {"error": exc_text(exc)}


def package_from_inspection_path(path):
    if not path:
        return None
    path = str(path).replace("\\", "/")
    if path.endswith(".uasset"):
        path = path[: -len(".uasset")]
    if path.startswith("MC_Tina/"):
        return "/Game/" + path[len("MC_Tina/") :]
    if path.startswith("/Game/"):
        return path.split(".")[0]
    return None


def normalise_selector(text):
    text = text.strip()
    if not text:
        return None
    if text.endswith(".uasset"):
        return package_from_inspection_path(text)
    if text.startswith("/Game/"):
        return text.rsplit(".", 1)[0] if "." in text.rsplit("/", 1)[-1] else text
    return package_from_inspection_path(text) or text


def read_manifest():
    env_assets = os.environ.get("MHPKG_GROOM_EXPORT_ASSETS", "").strip()
    manifest_path = Path(os.environ.get("MHPKG_GROOM_EXPORT_MANIFEST") or DEFAULT_MANIFEST)
    items = []
    if env_assets:
        for token in re.split(r"[,\n]", env_assets):
            package = normalise_selector(token)
            if package:
                items.append({"package_path": package, "expected_class": None, "origin": "env"})
    else:
        manifest = json.loads(manifest_path.read_text())
        for record in manifest.get("uassets", []):
            cls = record.get("package_class")
            if cls not in TARGET_CLASSES:
                continue
            package = package_from_inspection_path(record.get("path"))
            if package:
                items.append(
                    {
                        "package_path": package,
                        "expected_class": cls,
                        "origin": "inspection.uassets",
                        "source_path": record.get("path"),
                        "bytes": record.get("bytes"),
                    }
                )
    dedup = {}
    for item in items:
        dedup.setdefault(item["package_path"], item)
    items = sorted(
        dedup.values(),
        key=lambda item: (CLASS_ORDER.get(item.get("expected_class"), 99), item["package_path"]),
    )
    return {
        "manifest_path": str(manifest_path) if manifest_path.exists() else None,
        "items": items,
        "source": "env" if env_assets else "manifest",
    }


def jsonable(value, depth=0):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if depth > 3:
        return str(value)
    tname = type(value).__name__
    if tname in ("Name", "Text"):
        return str(value)
    if hasattr(value, "get_path_name") and hasattr(value, "get_class"):
        try:
            return {"object_path": value.get_path_name(), "class": value.get_class().get_name()}
        except Exception:
            pass
    if tname in ("Array", "tuple", "list"):
        try:
            return [jsonable(item, depth + 1) for item in value]
        except Exception:
            return str(value)
    if hasattr(value, "static_enum") or (hasattr(value, "value") and hasattr(value, "name")):
        return "%s.%s" % (type(value).__name__, getattr(value, "name", str(value)))
    return str(value)


def export_text(value, limit=8000):
    try:
        text = value.export_text()
        return text if len(text) <= limit else text[:limit] + "\n...[truncated]"
    except Exception:
        return None


def struct_field(value, name):
    try:
        return getattr(value, name)
    except Exception:
        return value.get_editor_property(name)


def vec3(value):
    return [float(struct_field(value, "x")), float(struct_field(value, "y")), float(struct_field(value, "z"))]


def bounds_dict(value):
    """BoxSphereBounds -> plain JSON."""
    try:
        return {
            "origin": vec3(struct_field(value, "origin")),
            "box_extent": vec3(struct_field(value, "box_extent")),
            "sphere_radius": float(struct_field(value, "sphere_radius")),
        }
    except Exception as exc:
        return {"error": exc_text(exc), "export_text": export_text(value)}


def box_dict(value):
    """Box -> plain JSON."""
    try:
        return {
            "min": vec3(struct_field(value, "min")),
            "max": vec3(struct_field(value, "max")),
            "is_valid": bool(struct_field(value, "is_valid")),
        }
    except Exception as exc:
        return {"error": exc_text(exc), "export_text": export_text(value)}


def try_call(obj, name, *args):
    try:
        return True, getattr(obj, name)(*args), None
    except Exception as exc:
        return False, None, exc_text(exc)


def get_prop(obj, name):
    try:
        return obj.get_editor_property(name), None
    except Exception as exc:
        return None, exc_text(exc)


class ExportRunner:
    def __init__(self, tmp_root):
        self.tmp_root = tmp_root
        if tmp_root.exists():
            # This is our own explicitly configured run directory.  Remove its
            # contents to avoid counting stale files as fresh export output.
            shutil.rmtree(tmp_root)
        tmp_root.mkdir(parents=True, exist_ok=True)
        self.attempts = []

    def run(self, obj, tag, extension, exporter=None, extra=None):
        path = self.tmp_root / (tag + extension)
        try:
            if path.exists():
                path.unlink()
        except Exception:
            pass
        before = {p.name for p in self.tmp_root.iterdir() if p.is_file()}
        record = {
            "tag": tag,
            "extension": extension,
            "exporter_class": exporter.get_class().get_name() if exporter is not None else None,
            "filename": str(path),
        }
        task = None
        try:
            task = unreal.AssetExportTask()
            task.object = obj
            task.filename = str(path)
            task.automated = True
            task.prompt = False
            task.replace_identical = True
            task.selected = False
            task.write_empty_files = False
            if exporter is not None:
                task.exporter = exporter
        except Exception as exc:
            record["task_setup_error"] = exc_text(exc)
            self.attempts.append(record)
            return record
        started = time.time()
        try:
            ok = bool(unreal.Exporter.run_asset_export_task(task))
            record["run_asset_export_task"] = ok
        except Exception as exc:
            record["run_error"] = exc_text(exc)
        record["elapsed_s"] = round(time.time() - started, 3)
        try:
            record["task_errors"] = [str(e) for e in task.errors]
        except Exception as exc:
            record["task_errors_error"] = exc_text(exc)
        record["file_exists"] = path.exists()
        record["file_size"] = path.stat().st_size if path.exists() else None
        after = {p.name for p in self.tmp_root.iterdir() if p.is_file()}
        record["new_files"] = sorted(after - before)
        # Do not permit a single unexpected export to consume the disk.
        if path.exists() and path.stat().st_size > MAX_SINGLE_EXPORT_BYTES:
            record["deleted_oversize"] = True
            try:
                path.unlink()
            except Exception:
                pass
        if extra:
            record.update(extra)
        self.attempts.append(record)
        return record


def parse_t3d(text):
    """Parse facts from an ObjectExporterT3D export of these assets."""
    begins = re.findall(
        r'Begin Object (?:Class=(\S+) )?Name="([^"]+)" ExportPath="([^"]+)"', text
    )
    distinct = {}
    for cls, name, export_path in begins:
        if cls and export_path not in distinct:
            distinct[export_path] = {"name": name, "class": cls.rsplit(".", 1)[-1]}
    class_counts = Counter(entry["class"] for entry in distinct.values())
    ed_nodes = sorted(entry["name"] for entry in distinct.values() if entry["class"] == "DataflowEdNode")
    subgraphs = sorted(entry["name"] for entry in distinct.values() if entry["class"] == "DataflowSubGraph")
    comments = sorted(entry["name"] for entry in distinct.values() if entry["class"] == "EdGraphNode_Comment")
    top_props = sorted(set(re.findall(r"^   ([A-Za-z_][A-Za-z0-9_]*)(?:\(\d+\))?=", text, re.M)))

    properties = {}
    # Outfit T3D exposes protected C++ fields (the Python getter refuses them).
    pieces = []
    for match in re.finditer(r"^\s*Pieces\((\d+)\)=\((.*)$", text, re.M):
        body = match.group(2)
        name_match = re.search(r'Name="([^"]*)"', body)
        guid_match = re.search(r"AssetGuid=([0-9A-Fa-f]+)", body)
        pieces.append(
            {
                "index": int(match.group(1)),
                "name": name_match.group(1) if name_match else None,
                "asset_guid": guid_match.group(1) if guid_match else None,
            }
        )
    # The same array appears in the inlined UChaosOutfit and on the asset.  Dedupe.
    if pieces:
        unique_pieces = {}
        for piece in pieces:
            unique_pieces.setdefault(piece["index"], piece)
        properties["pieces"] = [unique_pieces[key] for key in sorted(unique_pieces)]
        properties["pieces_occurrences_in_text"] = len(pieces)
    bodies = []
    for match in re.finditer(r'^\s*Bodies\((\d+)\)="([^"]+)"', text, re.M):
        bodies.append({"index": int(match.group(1)), "object_path": match.group(2)})
    if bodies:
        unique_bodies = {}
        for body in bodies:
            unique_bodies.setdefault(body["index"], body)
        properties["bodies"] = [unique_bodies[key] for key in sorted(unique_bodies)]
    collection = re.search(r"^\s*OutfitCollection=(.*)$", text, re.M)
    if collection:
        properties["outfit_collection_text"] = collection.group(1)[:300]
    outfit_ref = re.search(r"^\s*Outfit=(.*)$", text, re.M)
    if outfit_ref:
        properties["outfit_ref"] = outfit_ref.group(1)[:500]
    bounds_line = re.search(r"^   Bounds=(.*)$", text, re.M)
    if bounds_line:
        properties["bounds_text"] = bounds_line.group(1)
    guid = re.search(r"^   AssetGuid=([0-9A-Fa-f]+)$", text, re.M)
    if guid:
        properties["asset_guid"] = guid.group(1)
    skeleton = re.search(r'^\s*Skeleton=(.*)$', text, re.M)
    if skeleton:
        properties["skeleton_ref"] = skeleton.group(1)[:500]

    # Useful negative evidence for the buffer question.
    token_checks = {}
    for token in (
        "HairGroupsPlatformData",
        "HairDescriptionBulkData",
        "FHairStrandsBulkData",
        "HairGroupsInfo",
        "ClothCollections",
        "OutfitCollection",
        "Pieces(",
        "Bodies(",
    ):
        token_checks[token] = token in text

    nodes_by_class = {}
    for entry in distinct.values():
        nodes_by_class.setdefault(entry["class"], 0)
        nodes_by_class[entry["class"]] += 1

    return {
        "bytes": len(text.encode("utf-8")),
        "sha256": sha256_bytes(text.encode("utf-8")),
        "begin_object_lines": len(begins),
        "distinct_classed_objects": len(distinct),
        "class_counts_distinct": dict(sorted(class_counts.items())),
        "top_level_property_names": top_props,
        "dataflow_node_count": len(ed_nodes),
        "dataflow_node_names": ed_nodes,
        "dataflow_subgraph_count": len(subgraphs),
        "dataflow_subgraph_names": subgraphs,
        "dataflow_comment_node_count": len(comments),
        "properties": properties,
        "token_checks": token_checks,
    }


def read_obj_stats(path):
    """Counts and vertex bounds from the OBJ text exported by UE."""
    data = path.read_bytes()
    text = data.decode("utf-8", errors="replace")
    verts = []
    unique_verts = set()
    faces = 0
    vt = 0
    vn = 0
    for line in text.splitlines():
        if line.startswith("v "):
            parts = line.split()
            if len(parts) >= 4:
                try:
                    verts.append(tuple(float(part) for part in parts[1:4]))
                except Exception:
                    pass
        elif line.startswith("vt "):
            vt += 1
        elif line.startswith("vn "):
            vn += 1
        elif line.startswith("f "):
            faces += 1
    if not verts:
        return {"bytes": len(data), "v_lines": 0, "f_lines": faces}
    mins = [min(v[i] for v in verts) for i in range(3)]
    maxs = [max(v[i] for v in verts) for i in range(3)]
    return {
        "bytes": len(data),
        "sha256": sha256_bytes(data),
        "v_lines": len(verts),
        "unique_vertex_positions": len(set(verts)),
        "vt_lines": vt,
        "vn_lines": vn,
        "f_lines": faces,
        "bounds_obj_axes": {"min": mins, "max": maxs},
        "first_lines": text.splitlines()[:12],
    }


def read_mesh_entry(entry, groom_name):
    mesh_path = entry.get("object_path")
    record = {
        "groom": groom_name,
        "kind": entry.get("kind"),
        "group_index": entry.get("group_index"),
        "lod_index": entry.get("lod_index"),
        "imported_mesh": mesh_path,
    }
    if not mesh_path:
        record["load_ok"] = False
        record["reason"] = "imported_mesh is None"
        return record, None
    mesh = unreal.EditorAssetLibrary.load_asset(mesh_path)
    record["load_ok"] = mesh is not None
    if mesh is None:
        return record, None
    record["class"] = mesh.get_class().get_name()
    ok, value, err = try_call(mesh, "get_num_lods")
    if ok:
        record["num_lods"] = value
    else:
        record["num_lods_error"] = err
    ok, value, err = try_call(mesh, "get_num_sections", 0)
    if ok:
        record["num_sections_lod0"] = value
    else:
        record["num_sections_lod0_error"] = err
    ok, value, err = try_call(mesh, "get_num_vertices", 0)
    if ok:
        record["num_vertices_lod0"] = value
    else:
        record["num_vertices_lod0_error"] = err
    ok, value, err = try_call(mesh, "get_num_triangles", 0)
    if ok:
        record["num_triangles_lod0"] = value
    else:
        record["num_triangles_lod0_error"] = err
    ok, value, err = try_call(mesh, "get_num_nanite_triangles")
    if ok:
        record["num_nanite_triangles"] = value
    else:
        record["num_nanite_triangles_error"] = err
    for method, key in (("get_bounds", "bounds"), ("get_bounding_box", "bounding_box")):
        ok, value, err = try_call(mesh, method)
        if ok:
            record[key] = bounds_dict(value) if method == "get_bounds" else box_dict(value)
        else:
            record[key + "_error"] = err
    ok, value, err = try_call(mesh, "get_material", 0)
    if ok:
        record["material_slot0"] = jsonable(value)
    record["ue_export_text"] = export_text(mesh, 4000)
    return record, mesh


def main():
    started_at = utc_now()
    manifest = read_manifest()
    items = manifest["items"]
    out_json = Path(os.environ.get("MHPKG_GROOM_EXPORT_JSON") or DEFAULT_JSON)
    out_txt = Path(os.environ.get("MHPKG_GROOM_EXPORT_TXT") or DEFAULT_TXT)
    out_t3d_txt = Path(os.environ.get("MHPKG_GROOM_EXPORT_T3D_TXT") or DEFAULT_T3D_TXT)
    tmp_root = Path(os.environ.get("MHPKG_GROOM_EXPORT_TMP") or DEFAULT_TMP)
    keep_tmp = os.environ.get("MHPKG_GROOM_EXPORT_KEEP_TMP", "") in ("1", "true", "yes")
    for path in (out_json, out_txt, out_t3d_txt):
        path.parent.mkdir(parents=True, exist_ok=True)

    disk_before = disk_snapshot()
    runner = ExportRunner(tmp_root)

    engine_version = None
    try:
        engine_version = unreal.SystemLibrary.get_engine_version()
    except Exception:
        pass

    payload = {
        "schema": SCHEMA,
        "generated_utc": started_at,
        "engine": {
            "engine_version": str(engine_version) if engine_version else None,
            "python_version": sys.version.split()[0],
        },
        "inputs": {
            "manifest_path": manifest.get("manifest_path"),
            "asset_source": manifest.get("source"),
            "asset_count": len(items),
            "asset_packages": [item["package_path"] for item in items],
        },
        "disk": {"before": disk_before},
        "assets": [],
        "card_meshes": {"entries": [], "exported_representative": None},
        "observation_notes": [
            "This probe is read-only for the UC assets: AssetExportTask reads objects and writes only temporary files under MHPKG_GROOM_EXPORT_TMP. No project asset or Rust source was modified.",
            "T3D is UnrealEd's ObjectExporterT3D text export (SupportedClass=UObject). It serializes all reflected UPROPERTY values, including C++-protected fields, but cannot serialize non-UPROPERTY C++ members or FManagedArrayCollection contents.",
            "The temporary OBJ/FBX/T3D files are not deliverables; their sizes, sha256 of the representative OBJ, parsed counts/bounds, and textual T3D evidence are preserved in the JSON and the T3D text extract.",
        ],
    }

    # Keep the full T3D exports for the three target classes as small evidence text.
    t3d_extracts = []
    loaded_grooms = []
    successful_class_extension_probe = set()

    for item in items:
        package = item["package_path"]
        record = {
            "package_path": package,
            "expected_class": item.get("expected_class"),
            "origin": item.get("origin"),
            "uasset_bytes": item.get("bytes"),
            "load_ok": False,
            "export_attempts": [],
        }
        try:
            asset = unreal.EditorAssetLibrary.load_asset(package)
        except Exception as exc:
            record["load_error"] = exc_text(exc)
            payload["assets"].append(record)
            continue
        if asset is None:
            record["load_error"] = "load_asset returned None"
            payload["assets"].append(record)
            continue
        record["load_ok"] = True
        try:
            record["object_path"] = asset.get_path_name()
            record["class"] = asset.get_class().get_name()
            record["class_path"] = asset.get_class().get_path_name()
            record["object_name"] = asset.get_name()
            record["dir_name_count"] = len([n for n in dir(asset) if not n.startswith("_")])
            actual_class = record["class"]
            tag = asset.get_name()

            # First asset of each class: broader export-format probe.  Every
            # asset: T3D only (small text, does not export bulk buffers).
            probe_exts = []
            if actual_class not in successful_class_extension_probe:
                probe_exts = [".t3d", ".json", ".obj", ".fbx", ".abc", ".usda", ".gltf", ".glb"]
            else:
                probe_exts = [".t3d"]
            for extension in probe_exts:
                attempt = runner.run(asset, "%s_%s" % (actual_class, tag), extension)
                record["export_attempts"].append(attempt)
                if extension == ".t3d" and attempt.get("file_exists"):
                    successful_class_extension_probe.add(actual_class)

            # Locate the T3D output for this asset.
            t3d_path = tmp_root / ("%s_%s.t3d" % (actual_class, tag))
            if t3d_path.exists():
                t3d_text = t3d_path.read_text(errors="replace")
                record["t3d"] = parse_t3d(t3d_text)
                t3d_extracts.append(
                    "===== %s | %s | %s =====\n%s\n" % (actual_class, package, t3d_path.name, t3d_text)
                )
                record["t3d_file_size"] = t3d_path.stat().st_size
            else:
                record["t3d"] = None

            if actual_class == "GroomAsset":
                loaded_grooms.append((record, asset))
        except Exception as exc:
            record["probe_exception"] = traceback.format_exc(limit=8)
            record["probe_error"] = exc_text(exc)
        payload["assets"].append(record)

    # ------------------------------------------------------------------
    # External Dataflow assets (the male outfit / cloth pair references
    # DF_Casual_M_Outfit rather than an embedded graph).  Export these too so
    # that "0 DataflowEdNode objects" is not mistaken for an empty graph.
    # ------------------------------------------------------------------
    external_dfs = {}
    for record in payload["assets"]:
        if record.get("class") not in ("ChaosOutfitAsset", "ChaosClothAsset") or not record.get("load_ok"):
            continue
        try:
            a = unreal.EditorAssetLibrary.load_asset(record["package_path"])
            di = a.get_editor_property("dataflow_instance")
            dfa = di.get_editor_property("dataflow_asset")
        except Exception as exc:
            record["dataflow_asset_introspection_error"] = exc_text(exc)
            continue
        if dfa is None:
            continue
        try:
            dfa_path = dfa.get_path_name()
        except Exception as exc:
            record["dataflow_asset_path_error"] = exc_text(exc)
            continue
        record["dataflow_asset_path"] = dfa_path
        if dfa_path and ":" not in dfa_path:
            package = dfa_path.split(".")[0]
            entry = external_dfs.setdefault(
                package,
                {
                    "package_path": package,
                    "referenced_by": [],
                    "export_attempts": [],
                    "t3d": None,
                },
            )
            entry["referenced_by"].append(record["package_path"])
    payload["external_dataflow_assets"] = []
    for package, entry in external_dfs.items():
        asset = unreal.EditorAssetLibrary.load_asset(package)
        entry["load_ok"] = asset is not None
        if asset is None:
            payload["external_dataflow_assets"].append(entry)
            continue
        entry["object_path"] = asset.get_path_name()
        entry["class"] = asset.get_class().get_name()
        attempt = runner.run(asset, "Dataflow_" + asset.get_name(), ".t3d")
        entry["export_attempts"].append(attempt)
        tpath = tmp_root / ("Dataflow_%s.t3d" % asset.get_name())
        if tpath.exists():
            t3d_text = tpath.read_text(errors="replace")
            entry["t3d"] = parse_t3d(t3d_text)
            t3d_extracts.append(
                "===== Dataflow | %s | %s =====\n%s\n" % (package, tpath.name, t3d_text)
            )
        payload["external_dataflow_assets"].append(entry)

    # ------------------------------------------------------------------
    # Card / helmet StaticMesh geometry: real StaticMeshDescription reads.
    # ------------------------------------------------------------------
    card_entries = []
    representative_mesh = None
    representative_record = None
    for groom_record, groom_asset in loaded_grooms:
        try:
            cards = groom_asset.get_editor_property("hair_groups_cards")
        except Exception:
            cards = []
        try:
            meshes = groom_asset.get_editor_property("hair_groups_meshes")
        except Exception:
            meshes = []
        for label, source_entries, infer_kind in (
            ("cards", cards, "card"),
            ("meshes", meshes, "helmet_mesh"),
        ):
            for source_index, entry in enumerate(source_entries):
                try:
                    mesh_obj = entry.get_editor_property("imported_mesh")
                except Exception:
                    mesh_obj = None
                mesh_info = jsonable(mesh_obj)
                metric = {
                    "kind": infer_kind,
                    "groom": groom_asset.get_name(),
                    "source_array": label,
                    "source_index": source_index,
                    "group_index": jsonable(entry.get_editor_property("group_index"))
                    if source_index < len(source_entries)
                    else None,
                    "lod_index": jsonable(entry.get_editor_property("lod_index"))
                    if source_index < len(source_entries)
                    else None,
                    "imported_mesh": mesh_info,
                }
                if label == "cards":
                    try:
                        info = entry.get_editor_property("cards_info")
                        metric["cards_info_num_cards"] = jsonable(info.get_editor_property("num_cards"))
                        metric["cards_info_num_card_vertices"] = jsonable(
                            info.get_editor_property("num_card_vertices")
                        )
                    except Exception as exc:
                        metric["cards_info_error"] = exc_text(exc)
                if isinstance(mesh_info, dict):
                    mesh_path = mesh_info.get("object_path")
                else:
                    mesh_path = None
                if mesh_path:
                    entry_for_read = {}
                    entry_for_read.update(metric)
                    entry_for_read["object_path"] = mesh_path
                    mesh_record, mesh_handle = read_mesh_entry(entry_for_read, groom_asset.get_name())
                    mesh_record.update(
                        {k: metric[k] for k in ("source_array", "source_index") if k in metric}
                    )
                    # Copy cards_info comparison if present.
                    if "cards_info_num_card_vertices" in metric:
                        mesh_record["cards_info_num_card_vertices"] = metric[
                            "cards_info_num_card_vertices"
                        ]
                        mesh_record["vertices_match_cards_info"] = (
                            mesh_record.get("num_vertices_lod0")
                            == metric["cards_info_num_card_vertices"]
                        )
                    card_entries.append(mesh_record)
                    if representative_mesh is None and label == "cards":
                        representative_mesh = mesh_handle
                        representative_record = mesh_record
                else:
                    metric["load_ok"] = False
                    metric["reason"] = "imported_mesh is None"
                    card_entries.append(metric)

    payload["card_meshes"]["entries"] = card_entries

    # ------------------------------------------------------------------
    # Representative card LOD0: mesh description + OBJ/FBX/T3D exports.
    # ------------------------------------------------------------------
    rep = {
        "note": "First non-null hair_groups_cards[].imported_mesh in manifest order (Hair_L_HighPonytail group 0 LOD 0).",
        "mesh": representative_record,
    }
    if representative_mesh is not None:
        mesh = representative_mesh
        desc = None
        ok, value, err = try_call(mesh, "get_static_mesh_description", 0)
        rep["get_static_mesh_description"] = {
            "ok": ok,
            "object": jsonable(value) if ok else None,
            "error": err,
        }
        if ok and value is not None:
            desc = value
            md = {"class": desc.get_class().get_path_name()}
            for method in ("get_vertex_count", "get_triangle_count", "get_vertex_instance_count", "get_polygon_count"):
                ok2, v2, err2 = try_call(desc, method)
                if ok2:
                    md[method] = v2
                else:
                    md[method + "_error"] = err2
            # The mesh description exposes per-vertex positions through
            # get_vertex_position(FVertexID).  Read all of them for this one
            # representative card LOD and compute bounds plus a digest.
            vcount = md.get("get_vertex_count")
            if isinstance(vcount, int) and vcount > 0 and hasattr(unreal, "VertexID"):
                t0 = time.time()
                mins = [float("inf")] * 3
                maxs = [float("-inf")] * 3
                digest = hashlib.sha256()
                samples = []
                read_errors = 0
                for index in range(vcount):
                    try:
                        position = desc.get_vertex_position(unreal.VertexID(index))
                        xyz = [float(struct_field(position, "x")), float(struct_field(position, "y")), float(struct_field(position, "z"))]
                        for axis in range(3):
                            mins[axis] = min(mins[axis], xyz[axis])
                            maxs[axis] = max(maxs[axis], xyz[axis])
                        digest.update(struct.pack("<3f", *xyz))
                        if index < 5:
                            samples.append(xyz)
                    except Exception:
                        read_errors += 1
                md["all_vertices_read"] = read_errors == 0
                md["vertex_read_errors"] = read_errors
                md["vertex_positions_min"] = mins
                md["vertex_positions_max"] = maxs
                md["vertex_positions_sha256_float32_le"] = digest.hexdigest()
                md["first_5_vertex_positions"] = samples
                md["read_seconds"] = round(time.time() - t0, 3)
                if "bounding_box" in representative_record:
                    try:
                        bmin = representative_record["bounding_box"]["min"]
                        bmax = representative_record["bounding_box"]["max"]
                        md["max_abs_diff_vs_get_bounding_box"] = max(
                            max(abs(mins[i] - bmin[i]) for i in range(3)),
                            max(abs(maxs[i] - bmax[i]) for i in range(3)),
                        )
                    except Exception as exc:
                        md["compare_error"] = exc_text(exc)
                # Triangle connectivity sample: TriangleID(0) -> its vertex IDs.
                if hasattr(unreal, "TriangleID"):
                    ok3, tri, err3 = try_call(desc, "get_triangle_vertices", unreal.TriangleID(0))
                    if ok3:
                        md["triangle_0_vertex_ids"] = [int(struct_field(v, "id_value")) for v in tri]
                        md["triangle_0_vertex_ids_length"] = len(tri)
                    else:
                        md["triangle_0_vertex_ids_error"] = err3
                if hasattr(unreal, "VertexInstanceID"):
                    ok4, uv, err4 = try_call(desc, "get_vertex_instance_uv", unreal.VertexInstanceID(0), 0)
                    if ok4:
                        md["vertex_instance_0_uv0"] = {
                            "x": float(struct_field(uv, "x")),
                            "y": float(struct_field(uv, "y")),
                        }
                    else:
                        md["vertex_instance_0_uv0_error"] = err4
            rep["mesh_description"] = md

        # Real file exports for the representative card LOD0.
        rep_tag = "card_LOD0_Group0_Hair_L_HighPonytail"
        rep_attempts = []
        for extension in (".obj", ".t3d", ".fbx"):
            attempt = runner.run(mesh, rep_tag, extension)
            rep_attempts.append(attempt)
        rep["export_attempts"] = rep_attempts
        obj_path = tmp_root / (rep_tag + ".obj")
        if obj_path.exists():
            rep["obj_parse"] = read_obj_stats(obj_path)
            try:
                rep["obj_parse"]["unique_vertex_positions_match_get_num_vertices"] = (
                    rep["obj_parse"].get("unique_vertex_positions")
                    == representative_record.get("num_vertices_lod0")
                )
                rep["obj_parse"]["faces_match_get_num_triangles"] = (
                    rep["obj_parse"].get("f_lines")
                    == representative_record.get("num_triangles_lod0")
                )
            except Exception as exc:
                rep["obj_parse"]["comparison_error"] = exc_text(exc)
        for suffix in ("_UV1.obj", "_Internal.obj"):
            aux = tmp_root / (rep_tag + suffix)
            if aux.exists():
                rep.setdefault("exporter_aux_files", {})[suffix] = {
                    "bytes": aux.stat().st_size,
                    "first_line": aux.read_text(errors="replace").splitlines()[0][:200] if aux.stat().st_size else "",
                }
        fbx = tmp_root / (rep_tag + ".fbx")
        if fbx.exists():
            head = fbx.read_bytes()[:64]
            rep["fbx"] = {
                "bytes": fbx.stat().st_size,
                "magic_ascii": "Kaydara FBX Binary" if head.startswith(b"Kaydara FBX Binary") else None,
                "head_hex": head[:32].hex(),
            }
    payload["card_meshes"]["exported_representative"] = rep

    # ------------------------------------------------------------------
    # Exporter discovery: list Python-visible UExporter subclasses and their
    # SupportedClass, so absence of a groom/cloth/outfit exporter is checkable.
    # ------------------------------------------------------------------
    exporter_records = []
    for name in dir(unreal):
        candidate = getattr(unreal, name)
        try:
            if not (isinstance(candidate, type) and issubclass(candidate, unreal.Exporter) and candidate is not unreal.Exporter):
                continue
        except Exception:
            continue
        supported = None
        ext = None
        try:
            cdo = candidate.get_default_object()
            supported = cdo.get_editor_property("supported_class")
            ext = cdo.get_editor_property("format_extension")
        except Exception:
            pass
        exporter_records.append(
            {
                "name": name,
                "supported_class": getattr(supported, "get_path_name", lambda: str(supported))()
                if supported is not None
                else None,
                "format_extension": [str(x) for x in ext] if ext is not None else None,
            }
        )
    payload["exporter_surface"] = {
        "exporter_subclass_count": len(exporter_records),
        "exporters": exporter_records,
        "groom_class_specific_exporter_present": any(
            record["supported_class"] and "Groom" in record["supported_class"] for record in exporter_records
        ),
        "cloth_or_outfit_class_specific_exporter_present": any(
            record["supported_class"]
            and ("ChaosCloth" in record["supported_class"] or "ChaosOutfit" in record["supported_class"])
            for record in exporter_records
        ),
        "generic_t3d_supported_class": next(
            (record["supported_class"] for record in exporter_records if record["name"] == "ObjectExporterT3D"),
            None,
        ),
    }

    payload["groom_python_buffer_access"] = {
        "get_editor_property_hair_groups_platform_data": "recorded per-asset in access_errors from the earlier probe; this probe retries on first groom",
    }
    for record in payload["assets"]:
        if record.get("class") == "GroomAsset":
            # Re-run the reflection access on a fresh load to record exact error.
            try:
                a = unreal.EditorAssetLibrary.load_asset(record["package_path"])
                err = None
                try:
                    a.get_editor_property("hair_groups_platform_data")
                except Exception as exc:
                    err = exc_text(exc)
                record["hair_groups_platform_data_reflection"] = (
                    "readable" if err is None else err
                )
                method_names = [
                    n
                    for n in (
                        "get_hair_groups_platform_data",
                        "get_hair_description",
                        "get_hair_description_groups",
                        "load_hair_description",
                        "get_hair_groups_info",
                    )
                    if hasattr(a, n)
                ]
                record["groom_buffer_methods_visible_to_python"] = method_names
            except Exception as exc:
                record["hair_groups_platform_data_retry_error"] = exc_text(exc)

    # ------------------------------------------------------------------
    # Save T3D extracts (small), then clean temporary exports unless kept.
    # ------------------------------------------------------------------
    if t3d_extracts:
        out_t3d_txt.write_text(
            "# ObjectExporterT3D text extracts (AssetExportTask) for MC Tina groom / outfit / cloth\n"
            "# generated %s\n\n" % started_at
            + "\n".join(t3d_extracts)
        )
        payload["t3d_extract_file"] = str(out_t3d_txt)
        payload["t3d_extract_file_bytes"] = out_t3d_txt.stat().st_size

    temp_files = []
    for path in sorted(tmp_root.iterdir()):
        if path.is_file():
            temp_files.append({"name": path.name, "bytes": path.stat().st_size})
    payload["temp_exports"] = {
        "directory": str(tmp_root),
        "files": temp_files,
        "total_bytes": sum(item["bytes"] for item in temp_files),
        "kept": keep_tmp,
    }
    payload["disk"]["after_exports"] = disk_snapshot()
    if not keep_tmp:
        try:
            shutil.rmtree(tmp_root)
            payload["temp_exports"]["cleaned"] = True
        except Exception as exc:
            payload["temp_exports"]["cleanup_error"] = exc_text(exc)
    payload["disk"]["after_cleanup"] = disk_snapshot()
    payload["completed_utc"] = utc_now()

    # Lightweight text view.
    lines = []
    lines.append("MC Tina .mhpkg groom / card / outfit / cloth export probe")
    lines.append("schema: %s" % SCHEMA)
    lines.append("generated_utc: %s" % started_at)
    lines.append("engine: %s" % payload["engine"].get("engine_version"))
    lines.append("assets: %d" % len(payload["assets"]))
    for rec in payload["assets"]:
        lines.append("")
        lines.append("== %s (%s) ==" % (rec.get("object_name") or rec.get("class"), rec["package_path"]))
        lines.append("loaded=%s" % rec.get("load_ok"))
        for attempt in rec.get("export_attempts", []):
            lines.append(
                "  export %s: ok=%s exists=%s size=%s errors=%s"
                % (
                    attempt.get("extension"),
                    attempt.get("run_asset_export_task"),
                    attempt.get("file_exists"),
                    attempt.get("file_size"),
                    attempt.get("task_errors"),
                )
            )
        t3d = rec.get("t3d")
        if t3d:
            lines.append(
                "  t3d: %s bytes, nodes=%s, subgraphs=%s, top_props=%s"
                % (
                    t3d.get("bytes"),
                    t3d.get("dataflow_node_count"),
                    t3d.get("dataflow_subgraph_count"),
                    ",".join(t3d.get("top_level_property_names", [])),
                )
            )
            if t3d.get("properties", {}).get("pieces"):
                lines.append("  pieces: %s" % json.dumps(t3d["properties"]["pieces"]))
            if t3d.get("properties", {}).get("bodies"):
                lines.append("  bodies: %s" % json.dumps(t3d["properties"]["bodies"]))
    for entry in payload.get("external_dataflow_assets", []):
        lines.append("")
        lines.append("== external Dataflow %s ==" % entry.get("package_path"))
        lines.append("referenced_by=%s" % json.dumps(entry.get("referenced_by")))
        t3d = entry.get("t3d") or {}
        lines.append(
            "t3d nodes=%s subgraphs=%s bytes=%s"
            % (t3d.get("dataflow_node_count"), t3d.get("dataflow_subgraph_count"), t3d.get("bytes"))
        )
    entry = payload["card_meshes"]["exported_representative"]
    if entry:
        lines.append("")
        lines.append("== representative card LOD0 ==")
        lines.append(json.dumps(entry, ensure_ascii=False)[:4000])
    lines.append("")
    lines.append("== disk ==")
    for k in ("before", "after_exports", "after_cleanup"):
        lines.append("%s: %s" % (k, json.dumps(payload["disk"].get(k))))
    lines.append("temp_exports: %s" % json.dumps(payload["temp_exports"])[:2000])
    out_txt.write_text("\n".join(lines) + "\n")
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print("MHPKG_GROOM_EXPORT_PROBE done %s" % out_json, flush=True)


if __name__ == "__main__":
    main()
