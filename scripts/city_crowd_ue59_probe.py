#!/usr/bin/env python3
"""Optional Unreal Editor 5.9 load probe for the local City Sample Crowds corpus.

This is not a host-side script.  Run it inside Unreal's Python commandlet with
a throwaway project whose Content directory links the reference without
copying it:

    /tmp/citycrowd_probe/Content/CitySampleCrowd -> <reference>/CitySampleCrowd
    /tmp/citycrowd_probe/CityCrowdProbe.uproject  (PythonScriptPlugin enabled)

    "/Users/Shared/Epic Games/UE_5.9/Engine/Binaries/Mac/UnrealEditor-Cmd" \
      /tmp/citycrowd_probe/CityCrowdProbe.uproject \
      -run=pythonscript -script=<repo>/scripts/city_crowd_ue59_probe.py \
      -unattended -nop4 -nosplash -nullrhi -stdout -FullStdOutLogOutput \
      -DDC-ForceMemoryCache

The script loads a handful of assets read-only and writes measurements to
CITY_CROWD_UE59_OUT (default /tmp/citycrowd-probe.json).  It never saves an
asset and never renders.  Values measured with this probe are recorded in
docs/persona/city-crowd-reference-ue59.json.
"""

import json
import os
import time

import unreal

OUT = os.environ.get("CITY_CROWD_UE59_OUT", "/tmp/citycrowd-probe.json")
BASE = "/Game/CitySampleCrowd/Character"


def skeletal(mesh, subsystem):
    record = {}
    try:
        record["lod_count"] = int(subsystem.get_lod_count(mesh))
        record["lod0_sections"] = int(subsystem.get_num_sections(mesh, 0))
        record["lod0_vertices"] = int(subsystem.get_num_verts(mesh, 0))
        record["bones"] = len(subsystem.list_bones(mesh))
        record["morph_targets"] = [
            str(item) for item in subsystem.list_morph_targets(mesh)
        ]
    except Exception as exc:  # surface per-field failures instead of aborting
        record["error"] = "%s: %s" % (type(exc).__name__, str(exc)[:300])
    try:
        record["materials"] = len(mesh.get_editor_property("materials"))
        record["skeleton"] = mesh.get_editor_property("skeleton").get_name()
        bounds = mesh.get_bounds()
        record["bounds_cm"] = {
            "origin": [bounds.origin.x, bounds.origin.y, bounds.origin.z],
            "extent": [bounds.box_extent.x, bounds.box_extent.y, bounds.box_extent.z],
        }
    except Exception as exc:
        record["property_error"] = "%s: %s" % (type(exc).__name__, str(exc)[:300])
    return record


def main():
    subsystem = unreal.get_editor_subsystem(unreal.SkeletalMeshEditorSubsystem)
    result = {
        "schema": "city-crowd-ue59-load-probe/v1",
        "engine": unreal.SystemLibrary.get_engine_version(),
        "faces": [],
        "bodies": [],
        "base": [],
        "static_cards": [],
        "grooms": [],
    }

    face_paths = []
    for sex, ids in (
        ("Male", ["m_%03d" % i for i in range(1, 7)]),
        ("Female", ["f_%03d" % i for i in range(1, 7)]),
    ):
        for ident in ids:
            face_paths.append(
                "%s/%s/%s/Face/%s_nrw_FaceMesh" % (BASE, sex, ident, ident)
            )

    for path in face_paths:
        started = time.time()
        mesh = unreal.load_asset(path)
        item = {"path": path, "loaded": mesh is not None}
        if mesh is not None:
            item["class"] = mesh.get_class().get_name()
            item["measured"] = skeletal(mesh, subsystem)
        item["seconds"] = round(time.time() - started, 2)
        result["faces"].append(item)

    for sex, token in (("Male", "m"), ("Female", "f")):
        for tier, short in (
            ("NormalWeight", "nrw"),
            ("OverWeight", "ovw"),
            ("UnderWeight", "unw"),
        ):
            path = "%s/%s/%s/Meshes/%s_tal_%s_body" % (BASE, sex, tier, token, short)
            mesh = unreal.load_asset(path)
            item = {"path": path, "loaded": mesh is not None}
            if mesh is not None:
                item["measured"] = skeletal(mesh, subsystem)
            result["bodies"].append(item)

    base_path = "%s/Male/NormalWeight/Meshes/m_tal_nrw_base" % BASE
    base = unreal.load_asset(base_path)
    result["base"].append(
        {"path": base_path, "loaded": base is not None,
         "measured": skeletal(base, subsystem) if base is not None else None}
    )

    for suffix in (
        "Female/f_001/Hair/Hair/Hair_S_Coil_CardsMesh_Group0_LOD0",
        "Female/f_001/Hair/Helmets/Hair_S_Coil_Helmet_LOD5",
    ):
        path = "%s/%s" % (BASE, suffix)
        mesh = unreal.load_asset(path)
        item = {"path": path, "loaded": mesh is not None}
        if mesh is not None:
            item.update(
                {
                    "lod_count": mesh.get_num_lods(),
                    "lod0_vertices": mesh.get_num_vertices(0),
                    "lod0_triangles": mesh.get_num_triangles(0),
                    "lod0_sections": mesh.get_num_sections(0),
                }
            )
        result["static_cards"].append(item)

    for suffix in (
        "Female/f_001/Hair/Hair/Hair_S_Coil",
        "Female/GroomBindings/GB_f_001_nrw_FaceMesh_Hair_S_Coil",
    ):
        path = "%s/%s" % (BASE, suffix)
        obj = unreal.load_asset(path)
        item = {"path": path, "loaded": obj is not None}
        if obj is not None:
            item["class"] = obj.get_class().get_name()
            for prop in (
                "hair_groups_cards", "hair_groups_meshes", "hair_groups_lod",
                "hair_groups_materials", "hair_groups_rendering",
            ):
                try:
                    item[prop] = len(getattr(obj, "get_editor_property")(prop))
                except Exception as exc:
                    item[prop] = "ERR: %s" % str(exc)[:180]
        result["grooms"].append(item)

    with open(OUT, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=1, sort_keys=True)
    print("CITY_CROWD_UE59_DONE", OUT, flush=True)


main()
