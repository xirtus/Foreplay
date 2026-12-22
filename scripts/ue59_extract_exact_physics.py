# SPDX-License-Identifier: GPL-3.0-only
"""
Mac UE 5.9 Exact FluidFlux Physics Extractor (Step 1 + Step 2).

Exports:
  1. Full .t3d node graphs for all Blueprints, Materials, MaterialFunctions,
     NiagaraSystems, NiagaraEmitters, and NiagaraScripts under /Game/FluidFlux.
  2. Compiled translated HLSL (via r.DumpShaderDebugInfo=1) for all simulation,
     coastline, interaction, wave, tools, and master surface materials + Niagara.

Run via:
  "/Users/Shared/Epic Games/UE_5.9/Engine/Binaries/Mac/UnrealEditor-Cmd" \
    "<repo>/port_mounts/oracle-runs/ue59-fluidflux/FluidFluxOracle.uproject" \
    -RenderOffScreen -Unattended -NoSplash -NOSOUND -NoLogTimes \
    '-ini:Engine:[ConsoleVariables]:r.DumpShaderDebugInfo=1' \
    '-ini:Engine:[ConsoleVariables]:r.DumpShaderDebugShortNames=0' \
    -ExecutePythonScript="<repo>/scripts/ue59_extract_exact_physics.py"
"""

import json
import os
import pathlib
import shutil
import unreal

ORACLE_ROOT = pathlib.Path(
    "/Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/port_mounts/oracle-runs/ue59-fluidflux"
)
EXPORTS_DIR = ORACLE_ROOT / "exports"
T3D_DIR = EXPORTS_DIR / "t3d"
HLSL_OUT = EXPORTS_DIR / "hlsl_dumped"
SHADER_DBG = ORACLE_ROOT / "Saved" / "ShaderDebugInfo" / "METAL_SM6"

T3D_CLASSES = {
    "Blueprint",
    "Material",
    "MaterialFunction",
    "NiagaraSystem",
    "NiagaraEmitter",
    "NiagaraScript",
}

RECOMPILE_SUBPATHS = (
    "/Game/FluidFlux/Simulation/",
    "/Game/FluidFlux/Coastline/",
    "/Game/FluidFlux/Interaction/",
    "/Game/FluidFlux/Waves/",
    "/Game/FluidFlux/Tools/",
)

KEY_SURFACE_MATERIALS = {
    "/Game/FluidFlux/Surface/Materials/M_FluxSurfaceOver",
    "/Game/FluidFlux/Surface/Materials/M_FluxSurfaceUnder",
    "/Game/FluidFlux/Surface/Underwater/M_FogVolumePostprocess",
    "/Game/FluidFlux/Surface/Glass/Materials/M_FogVolumeGlass",
    "/Game/FluidFlux/Demo/Tools/CausticsGenerator/M_CausticsGenerator",
    "/Game/FluidFlux/Demo/Tools/CausticsGenerator/M_CausticsProcessFrame",
}


def export_t3d(obj, out_path: pathlib.Path) -> bool:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    task = unreal.AssetExportTask()
    task.set_editor_property("object", obj)
    task.set_editor_property("filename", str(out_path))
    task.set_editor_property("automated", True)
    task.set_editor_property("prompt", False)
    task.set_editor_property("replace_identical", True)
    return bool(unreal.Exporter.run_asset_export_task(task))


def main():
    T3D_DIR.mkdir(parents=True, exist_ok=True)
    HLSL_OUT.mkdir(parents=True, exist_ok=True)

    unreal.SystemLibrary.execute_console_command(None, "r.DumpShaderDebugInfo 1")
    unreal.SystemLibrary.execute_console_command(None, "r.DumpShaderDebugShortNames 0")

    reg = unreal.AssetRegistryHelpers.get_asset_registry()
    assets = reg.get_assets_by_path("/Game/FluidFlux", recursive=True)
    unreal.log(f"[ExactExtract] Found {len(assets)} assets under /Game/FluidFlux")

    manifest = {
        "t3d_exported": [],
        "t3d_failed": [],
        "recompiled_materials": [],
        "loaded_niagara": [],
    }

    materials_to_compile = []

    for ad in assets:
        cls = str(ad.asset_class_path.asset_name)
        pkg = str(ad.package_name)
        if cls not in T3D_CLASSES:
            continue

        obj = unreal.EditorAssetLibrary.load_asset(pkg)
        if obj is None:
            manifest["t3d_failed"].append({"package": pkg, "class": cls, "reason": "load_none"})
            continue

        rel = pkg.replace("/Game/FluidFlux/", "")
        t3d_path = T3D_DIR / cls / f"{rel}.t3d"
        ok = export_t3d(obj, t3d_path)
        if ok and t3d_path.exists():
            manifest["t3d_exported"].append({
                "package": pkg,
                "class": cls,
                "t3d": str(t3d_path.relative_to(EXPORTS_DIR)),
                "bytes": t3d_path.stat().st_size,
            })
        else:
            manifest["t3d_failed"].append({"package": pkg, "class": cls, "reason": "export_false"})

        if cls == "Material":
            if not pkg.endswith("_Substrate") and (
                pkg.startswith(RECOMPILE_SUBPATHS) or pkg in KEY_SURFACE_MATERIALS
            ):
                materials_to_compile.append((pkg, obj))
        elif cls in ("NiagaraSystem", "NiagaraScript"):
            manifest["loaded_niagara"].append(pkg)

    unreal.log(f"[ExactExtract] Recompiling {len(materials_to_compile)} FluidFlux materials...")
    for pkg, mat in materials_to_compile:
        try:
            unreal.MaterialEditingLibrary.recompile_material(mat)
            manifest["recompiled_materials"].append(pkg)
        except Exception as e:
            unreal.log_warning(f"[ExactExtract] recompile failed {pkg}: {e}")

    try:
        acm = unreal.AssetCompilingManager.get()
        unreal.log(f"[ExactExtract] Waiting on {acm.get_num_remaining_assets()} compiling assets...")
        acm.finish_all_compilation()
        unreal.log(f"[ExactExtract] Compilation finished, remaining={acm.get_num_remaining_assets()}")
    except Exception as e:
        unreal.log_warning(f"[ExactExtract] AssetCompilingManager error: {e}")

    # Index and copy key ShaderDebugInfo files (DebugCompile.usf, rewritten.hlsl, reflection.json)
    dumped_index = []
    if SHADER_DBG.exists():
        for mat_dir in sorted(SHADER_DBG.iterdir()):
            if not mat_dir.is_dir():
                continue
            dbg_files = list(mat_dir.rglob("*_DebugCompile.usf")) + list(mat_dir.rglob("*.rewritten.hlsl"))
            if not dbg_files:
                continue
            # Pick PostProcess/TextureGraph/Niagara/BasePass shaders
            copied = []
            for f in sorted(dbg_files):
                rel_dbg = f.relative_to(SHADER_DBG)
                dst = HLSL_OUT / rel_dbg
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst)
                copied.append(str(rel_dbg))
                refl = f.parent / (f.name.split(".")[0].replace("_DebugCompile", "") + ".reflection.json")
                if refl.exists():
                    dst_r = HLSL_OUT / refl.relative_to(SHADER_DBG)
                    shutil.copy2(refl, dst_r)
            dumped_index.append({"dir": mat_dir.name, "files": copied})

    manifest["shader_debug_dirs"] = len(dumped_index)
    (EXPORTS_DIR / "exact_extract_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    (HLSL_OUT / "index.json").write_text(
        json.dumps(dumped_index, indent=2), encoding="utf-8"
    )
    unreal.log(
        f"[ExactExtract] DONE: t3d={len(manifest['t3d_exported'])} (failed={len(manifest['t3d_failed'])}), "
        f"recompiled={len(manifest['recompiled_materials'])}, shader_dirs={len(dumped_index)}"
    )


if __name__ == "__main__":
    main()
