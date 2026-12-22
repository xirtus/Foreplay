# SPDX-License-Identifier: GPL-3.0-only
"""
Mac UE 5.9 Headless FluidFlux Exact Extractor (HLSL, Material Graphs, Textures, LUTs, Audio).

Run via:
  "/Users/Shared/Epic Games/UE_5.9/Engine/Binaries/Mac/UnrealEditor-Cmd" \
    "<repo>/port_mounts/oracle-runs/ue59-fluidflux/FluidFluxOracle.uproject" \
    -NullRHI -Unattended -NoSplash -NoLogTimes \
    -ExecutePythonScript="<repo>/scripts/ue59_mac_fluidflux_extract.py"
"""

import json
import os
import pathlib
import unreal

OUT_DIR = pathlib.Path(
    "/Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/port_mounts/oracle-runs/ue59-fluidflux/exports"
)
TEX_DIR = OUT_DIR / "textures"
AUDIO_DIR = OUT_DIR / "audio"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TEX_DIR.mkdir(parents=True, exist_ok=True)
AUDIO_DIR.mkdir(parents=True, exist_ok=True)


def safe_str(v):
    try:
        return str(v)
    except Exception:
        return repr(v)


def extract_custom_hlsl_from_object(obj):
    """Inspect a Material or MaterialFunction for Custom HLSL nodes & key expressions."""
    snippets = []
    try:
        # In UE5 Python, MaterialEditingLibrary can inspect expressions or we can iterate subobjects
        if isinstance(obj, unreal.Material):
            num = unreal.MaterialEditingLibrary.get_num_material_expressions(obj)
        elif isinstance(obj, unreal.MaterialFunction):
            num = unreal.MaterialEditingLibrary.get_num_material_expressions_in_function(obj)
        else:
            num = 0
    except Exception:
        num = 0

    # Walk all MaterialExpressionCustom subobjects owned by this package via export_text
    try:
        exporter = unreal.AssetExportTask()
        exporter.set_editor_property("object", obj)
        exporter.set_editor_property("automated", True)
        exporter.set_editor_property("prompt", False)
        exporter.set_editor_property("exporter", None)
        tmp_path = str(OUT_DIR / "_tmp_export.t3d")
        exporter.set_editor_property("filename", tmp_path)
        if unreal.Exporter.run_asset_export_task(exporter) and os.path.exists(tmp_path):
            txt = pathlib.Path(tmp_path).read_text(encoding="utf-8", errors="replace")
            os.remove(tmp_path)
            # Extract MaterialExpressionCustom Code="..." blocks
            lines = txt.splitlines()
            in_custom = False
            cur_name = ""
            cur_desc = ""
            cur_code = ""
            cur_inputs = []
            for line in lines:
                s = line.strip()
                if s.startswith("Begin Object Class=/Script/Engine.MaterialExpressionCustom "):
                    in_custom = True
                    cur_name = s
                    cur_desc = ""
                    cur_code = ""
                    cur_inputs = []
                elif in_custom and s.startswith("End Object"):
                    if cur_code or cur_desc:
                        snippets.append({
                            "node": cur_name,
                            "description": cur_desc,
                            "inputs": cur_inputs,
                            "code": cur_code,
                        })
                    in_custom = False
                elif in_custom:
                    if s.startswith("Code="):
                        cur_code = s[5:]
                    elif s.startswith("Description="):
                        cur_desc = s[12:]
                    elif s.startswith("Inputs("):
                        cur_inputs.append(s)
            return num, snippets, len(txt)
    except Exception as e:
        unreal.log_warning(f"T3D export failed for {obj.get_path_name()}: {e}")
    return num, snippets, 0


def main():
    reg = unreal.AssetRegistryHelpers.get_asset_registry()
    assets = reg.get_assets_by_path("/Game/FluidFlux", recursive=True)
    unreal.log(f"[FluidFluxOracle] Found {len(assets)} assets under /Game/FluidFlux")

    hlsl_report = {
        "total_assets": len(assets),
        "materials": [],
        "material_functions": [],
        "material_instances": [],
        "textures": [],
        "audio": [],
        "niagara_systems": [],
        "errors": [],
    }

    for ad in assets:
        cls = str(ad.asset_class_path.asset_name)
        pkg = str(ad.package_name)
        obj_path = str(ad.to_soft_object_path())

        if cls in ("Material", "MaterialFunction"):
            try:
                obj = unreal.EditorAssetLibrary.load_asset(pkg)
                if obj is None:
                    continue
                num_expr, custom_hlsl, t3d_bytes = extract_custom_hlsl_from_object(obj)
                entry = {
                    "package": pkg,
                    "class": cls,
                    "num_expressions": num_expr,
                    "t3d_bytes": t3d_bytes,
                    "custom_hlsl_count": len(custom_hlsl),
                    "custom_hlsl": custom_hlsl,
                }
                if cls == "Material":
                    hlsl_report["materials"].append(entry)
                else:
                    hlsl_report["material_functions"].append(entry)
            except Exception as e:
                hlsl_report["errors"].append({"package": pkg, "class": cls, "error": safe_str(e)})

        elif cls == "MaterialInstanceConstant":
            try:
                mi = unreal.EditorAssetLibrary.load_asset(pkg)
                if mi is None:
                    continue
                parent = mi.get_editor_property("parent")
                scalars = {}
                for p in mi.get_editor_property("scalar_parameter_values"):
                    scalars[str(p.parameter_info.name)] = float(p.parameter_value)
                vectors = {}
                for p in mi.get_editor_property("vector_parameter_values"):
                    v = p.parameter_value
                    vectors[str(p.parameter_info.name)] = [float(v.r), float(v.g), float(v.b), float(v.a)]
                textures = {}
                for p in mi.get_editor_property("texture_parameter_values"):
                    tv = p.parameter_value
                    textures[str(p.parameter_info.name)] = tv.get_path_name() if tv else None
                hlsl_report["material_instances"].append({
                    "package": pkg,
                    "parent": parent.get_path_name() if parent else None,
                    "scalars": scalars,
                    "vectors": vectors,
                    "textures": textures,
                })
            except Exception as e:
                hlsl_report["errors"].append({"package": pkg, "class": cls, "error": safe_str(e)})

        elif cls == "Texture2D":
            try:
                tex = unreal.EditorAssetLibrary.load_asset(pkg)
                if tex is None:
                    continue
                rel = pkg.replace("/Game/FluidFlux/", "").replace("/", "__")
                out_png = str(TEX_DIR / f"{rel}.png")
                task = unreal.AssetExportTask()
                task.set_editor_property("object", tex)
                task.set_editor_property("filename", out_png)
                task.set_editor_property("automated", True)
                task.set_editor_property("prompt", False)
                task.set_editor_property("replace_identical", True)
                ok = unreal.Exporter.run_asset_export_task(task)
                # Fallback to .tga / .exr if png fails (e.g., HDR/float LUTs)
                final_file = out_png if (ok and os.path.exists(out_png)) else None
                if final_file is None:
                    out_exr = str(TEX_DIR / f"{rel}.exr")
                    task.set_editor_property("filename", out_exr)
                    ok2 = unreal.Exporter.run_asset_export_task(task)
                    if ok2 and os.path.exists(out_exr):
                        final_file = out_exr
                hlsl_report["textures"].append({
                    "package": pkg,
                    "size_x": int(tex.blueprint_get_size_x()),
                    "size_y": int(tex.blueprint_get_size_y()),
                    "srgb": bool(tex.get_editor_property("srgb")),
                    "compression": safe_str(tex.get_editor_property("compression_settings")),
                    "exported_file": final_file,
                })
            except Exception as e:
                hlsl_report["errors"].append({"package": pkg, "class": cls, "error": safe_str(e)})

        elif cls == "SoundWave":
            try:
                sw = unreal.EditorAssetLibrary.load_asset(pkg)
                if sw is None:
                    continue
                rel = pkg.replace("/Game/FluidFlux/", "").replace("/", "__")
                out_wav = str(AUDIO_DIR / f"{rel}.wav")
                task = unreal.AssetExportTask()
                task.set_editor_property("object", sw)
                task.set_editor_property("filename", out_wav)
                task.set_editor_property("automated", True)
                task.set_editor_property("prompt", False)
                task.set_editor_property("replace_identical", True)
                ok = unreal.Exporter.run_asset_export_task(task)
                hlsl_report["audio"].append({
                    "package": pkg,
                    "exported_file": out_wav if (ok and os.path.exists(out_wav)) else None,
                })
            except Exception as e:
                hlsl_report["errors"].append({"package": pkg, "class": cls, "error": safe_str(e)})

        elif cls == "NiagaraSystem":
            hlsl_report["niagara_systems"].append({"package": pkg})

    out_json = OUT_DIR / "fluidflux_ue59_extract.json"
    out_json.write_text(json.dumps(hlsl_report, indent=2), encoding="utf-8")
    custom_total = sum(m["custom_hlsl_count"] for m in hlsl_report["materials"]) + sum(
        m["custom_hlsl_count"] for m in hlsl_report["material_functions"]
    )
    tex_ok = sum(1 for t in hlsl_report["textures"] if t["exported_file"])
    aud_ok = sum(1 for a in hlsl_report["audio"] if a["exported_file"])
    unreal.log(
        f"[FluidFluxOracle] DONE: materials={len(hlsl_report['materials'])}, "
        f"mat_funcs={len(hlsl_report['material_functions'])}, custom_hlsl_nodes={custom_total}, "
        f"MIs={len(hlsl_report['material_instances'])}, textures={tex_ok}/{len(hlsl_report['textures'])}, "
        f"audio={aud_ok}/{len(hlsl_report['audio'])}, errors={len(hlsl_report['errors'])}"
    )


if __name__ == "__main__":
    main()
