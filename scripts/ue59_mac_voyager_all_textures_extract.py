#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""UE 5.9 Headless Python Extractor for all remaining Voyager Texture2Ds, TextureCubes, and TextureLightProfiles."""
import json
import os
import sqlite3
from pathlib import Path
import unreal

ARCHIVE = Path("/Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/port_mounts/port-archives/voyager-fps")
SCENE = ARCHIVE / "scene"
EXTRA_DIR = SCENE / "textures_extra"
CUBES_DIR = SCENE / "textures_cube"
IES_DIR = SCENE / "textures_ies"


def main():
    EXTRA_DIR.mkdir(parents=True, exist_ok=True)
    CUBES_DIR.mkdir(parents=True, exist_ok=True)
    IES_DIR.mkdir(parents=True, exist_ok=True)

    # Already-extracted Texture2D file_ids from scene/textures/<id>_<name>.png
    already_ids = set()
    for p in (SCENE / "textures").glob("*.png"):
        head = p.name.split("_", 1)[0]
        if head.isdigit():
            already_ids.add(int(head))

    con = sqlite3.connect(str(ARCHIVE / "reference" / "index.sqlite"))
    rows_2d = con.execute("SELECT id, path FROM files WHERE class='Texture2D'").fetchall()
    rows_cube = con.execute("SELECT id, path FROM files WHERE class='TextureCube'").fetchall()
    rows_ies = con.execute("SELECT id, path FROM files WHERE class='TextureLightProfile'").fetchall()
    con.close()

    def content_to_obj_path(cpath: str) -> str:
        # Content/Voyager/Foo/Bar.uasset -> /Game/Voyager/Foo/Bar.Bar
        rel = cpath[len("Content/"):-len(".uasset")]
        name = rel.rsplit("/", 1)[-1]
        return f"/Game/{rel}.{name}"

    def export_one(obj, out_path: Path) -> bool:
        if out_path.exists() and out_path.stat().st_size > 0:
            return True
        task = unreal.AssetExportTask()
        task.set_editor_property("object", obj)
        task.set_editor_property("filename", str(out_path))
        task.set_editor_property("automated", True)
        task.set_editor_property("prompt", False)
        task.set_editor_property("replace_identical", True)
        return bool(unreal.Exporter.run_asset_export_task(task)) and out_path.exists() and out_path.stat().st_size > 0

    exported_2d = []
    errors = []

    missing_2d = [(fid, p) for fid, p in rows_2d if fid not in already_ids]
    unreal.log(f"[VoyagerTexExtra] Missing Texture2D={len(missing_2d)}, Cubes={len(rows_cube)}, IES={len(rows_ies)}")

    for fid, cpath in missing_2d:
        obj_path = content_to_obj_path(cpath)
        name = Path(cpath).stem
        asset = unreal.EditorAssetLibrary.load_asset(obj_path)
        if asset is None:
            errors.append({"id": fid, "path": cpath, "error": "load_failed"})
            continue
        out_png = EXTRA_DIR / f"{fid}_{name}.png"
        if export_one(asset, out_png):
            exported_2d.append({"id": fid, "path": cpath, "file": f"textures_extra/{out_png.name}", "bytes": out_png.stat().st_size})
            continue
        # Fallback to .tga or .exr for HDR/float Texture2Ds
        out_tga = EXTRA_DIR / f"{fid}_{name}.tga"
        if export_one(asset, out_tga):
            exported_2d.append({"id": fid, "path": cpath, "file": f"textures_extra/{out_tga.name}", "bytes": out_tga.stat().st_size})
            continue
        out_exr = EXTRA_DIR / f"{fid}_{name}.exr"
        if export_one(asset, out_exr):
            exported_2d.append({"id": fid, "path": cpath, "file": f"textures_extra/{out_exr.name}", "bytes": out_exr.stat().st_size})
            continue
        errors.append({"id": fid, "path": cpath, "error": "export_failed"})

    exported_cubes = []
    for fid, cpath in rows_cube:
        obj_path = content_to_obj_path(cpath)
        name = Path(cpath).stem
        asset = unreal.EditorAssetLibrary.load_asset(obj_path)
        if asset is None:
            errors.append({"id": fid, "path": cpath, "error": "cube_load_failed"})
            continue
        out_hdr = CUBES_DIR / f"{fid}_{name}.hdr"
        if export_one(asset, out_hdr):
            exported_cubes.append({"id": fid, "path": cpath, "file": f"textures_cube/{out_hdr.name}", "bytes": out_hdr.stat().st_size})
        else:
            errors.append({"id": fid, "path": cpath, "error": "cube_export_failed"})

    exported_ies = []
    for fid, cpath in rows_ies:
        obj_path = content_to_obj_path(cpath)
        name = Path(cpath).stem
        asset = unreal.EditorAssetLibrary.load_asset(obj_path)
        if asset is None:
            errors.append({"id": fid, "path": cpath, "error": "ies_load_failed"})
            continue
        out_ies = IES_DIR / f"{fid}_{name}.ies"
        if export_one(asset, out_ies):
            exported_ies.append({"id": fid, "path": cpath, "file": f"textures_ies/{out_ies.name}", "bytes": out_ies.stat().st_size})
        else:
            out_hdr = IES_DIR / f"{fid}_{name}.hdr"
            if export_one(asset, out_hdr):
                exported_ies.append({"id": fid, "path": cpath, "file": f"textures_ies/{out_hdr.name}", "bytes": out_hdr.stat().st_size})
            else:
                errors.append({"id": fid, "path": cpath, "error": "ies_export_failed"})

    manifest = {
        "schema": "foreplay.voyager_textures_extra/1",
        "already_2d_count": len(already_ids),
        "exported_2d_count": len(exported_2d),
        "total_2d_covered": len(already_ids) + len(exported_2d),
        "exported_cube_count": len(exported_cubes),
        "exported_ies_count": len(exported_ies),
        "error_count": len(errors),
        "textures_2d": exported_2d,
        "textures_cube": exported_cubes,
        "textures_ies": exported_ies,
        "errors": errors,
    }
    (SCENE / "textures_extra_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    unreal.log(
        f"[VoyagerTexExtra] DONE: 2D={len(exported_2d)}/{len(missing_2d)}, "
        f"Cube={len(exported_cubes)}/{len(rows_cube)}, IES={len(exported_ies)}/{len(rows_ies)}, errors={len(errors)}"
    )


if __name__ == "__main__":
    main()
