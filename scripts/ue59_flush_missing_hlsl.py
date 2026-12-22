# SPDX-License-Identifier: GPL-3.0-only
"""Flush remaining FluidFlux simulation/surface materials to Saved/ShaderDebugInfo/METAL_SM6.

Run with UnrealEditor (not -Cmd) so Slate post-tick pumps FAssetCompilingManager to completion:
  "/Users/Shared/Epic Games/UE_5.9/Engine/Binaries/Mac/UnrealEditor" \
    "<repo>/port_mounts/oracle-runs/ue59-fluidflux/FluidFluxOracle.uproject" \
    -RenderOffScreen -Unattended -NoSplash -NOSOUND -NoLogTimes \
    '-ini:Engine:[ConsoleVariables]:r.DumpShaderDebugInfo=1' \
    '-ini:Engine:[ConsoleVariables]:r.DumpShaderDebugShortNames=0' \
    -ExecutePythonScript="<repo>/scripts/ue59_flush_missing_hlsl.py"
"""

import json
import pathlib
import shutil
import unreal

ORACLE_ROOT = pathlib.Path(
    "/Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/port_mounts/oracle-runs/ue59-fluidflux"
)
HLSL_OUT = ORACLE_ROOT / "exports" / "hlsl_dumped"
SHADER_DBG = ORACLE_ROOT / "Saved" / "ShaderDebugInfo" / "METAL_SM6"

TARGETS = [
    "/Game/FluidFlux/Simulation/Materials/M_HeightWetClear",
    "/Game/FluidFlux/Simulation/Materials/M_HeightWetUpdate",
    "/Game/FluidFlux/Simulation/Modifiers/Materials/Shapes/M_FluxModifierSource",
    "/Game/FluidFlux/Simulation/Modifiers/Materials/M_FluxModifierForce",
    "/Game/FluidFlux/Simulation/Modifiers/Materials/M_FluxModifierWhirlpool",
    "/Game/FluidFlux/Simulation/Modifiers/Materials/M_FluxModifierWave",
    "/Game/FluidFlux/Interaction/Materials/SolverRipple/M_InteractionSolverRipple",
    "/Game/FluidFlux/Interaction/Materials/SolverRipple/M_InteractionInputSphereRipple",
    "/Game/FluidFlux/Interaction/Materials/M_GenerateNormalMap",
    "/Game/FluidFlux/Coastline/Materials/M_CombineCoastlineData",
    "/Game/FluidFlux/Tools/DistanceField/Materials/M_JumpFloodInitialize",
    "/Game/FluidFlux/Tools/DistanceField/Materials/M_JumpFloodIteration",
    "/Game/FluidFlux/Tools/DistanceField/Materials/M_JumpFloodResult",
    "/Game/FluidFlux/Surface/Underwater/Materials/M_FluxSurfaceUnder",
    "/Game/FluidFlux/Surface/Underwater/Materials/M_FogVolumePostprocess",
    "/Game/FluidFlux/Surface/Underwater/Materials/M_FogVolumeGlass",
    "/Game/FluidFlux/Demo/Tools/CausticsGenerator/Materials/M_CausticsGenerator",
    "/Game/FluidFlux/Demo/Tools/CausticsGenerator/Materials/M_CausticsProcessFrame",
]


class FlushRunner:
    def __init__(self):
        unreal.SystemLibrary.execute_console_command(None, "r.DumpShaderDebugInfo 1")
        unreal.SystemLibrary.execute_console_command(None, "r.DumpShaderDebugShortNames 0")
        self.expected = set()
        for pkg in TARGETS:
            name = pkg.split("/")[-1]
            existing = [d for d in SHADER_DBG.glob(f"{name}_*") if list(d.rglob("*_DebugCompile.usf"))]
            if existing:
                continue
            mat = unreal.EditorAssetLibrary.load_asset(pkg)
            if mat:
                unreal.MaterialEditingLibrary.recompile_material(mat)
                self.expected.add(name)
            else:
                unreal.log_warning(f"[FlushHLSL] Could not load {pkg}")
        unreal.log(f"[FlushHLSL] Queued {len(self.expected)} missing materials: {sorted(self.expected)}")
        self.ticks = 0
        self.handle = unreal.register_slate_post_tick_callback(self.on_tick)

    def finish(self):
        if self.handle:
            unreal.unregister_slate_post_tick_callback(self.handle)
            self.handle = None
        dumped_index = []
        if SHADER_DBG.exists():
            for mat_dir in sorted(SHADER_DBG.iterdir()):
                if not mat_dir.is_dir():
                    continue
                dbg_files = list(mat_dir.rglob("*_DebugCompile.usf")) + list(mat_dir.rglob("*.rewritten.hlsl"))
                if not dbg_files:
                    continue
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
        (HLSL_OUT / "index.json").write_text(json.dumps(dumped_index, indent=2), encoding="utf-8")
        unreal.log(f"[FlushHLSL] DONE: total shader_dirs={len(dumped_index)}")
        unreal.SystemLibrary.quit_editor()

    def on_tick(self, dt):
        self.ticks += 1
        done = {
            name for name in self.expected
            if any(list(d.rglob("*_DebugCompile.usf")) for d in SHADER_DBG.glob(f"{name}_*"))
        }
        if len(done) == len(self.expected) and self.ticks > 10:
            unreal.log(f"[FlushHLSL] All {len(done)} materials dumped at tick {self.ticks}!")
            self.finish()
        elif self.ticks > 300:
            unreal.log_warning(f"[FlushHLSL] Timeout at tick {self.ticks}: got {len(done)}/{len(self.expected)} ({sorted(self.expected - done)})")
            self.finish()


_RUNNER = FlushRunner()
