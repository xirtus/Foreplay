# SPDX-License-Identifier: GPL-3.0-only
"""
Mac Metal UE 5.9 FluidFlux Numeric Physics Tensor Oracle (Synchronous Editor-Cmd/Editor).

Loads each canonical FluidFlux showcase map synchronously, resets BP_FluxSimulationDomain
to a clean deterministic initial state, steps exact iteration checkpoints [0, 1, 10, 60, 120],
and dumps raw unnormalized float32 RenderTarget tensors + parameters.

Run via:
  "/Users/Shared/Epic Games/UE_5.9/Engine/Binaries/Mac/UnrealEditor" \
    "<repo>/port_mounts/oracle-runs/ue59-fluidflux/FluidFluxOracle.uproject" \
    -Unattended -NoSplash -NOSOUND -ResX=320 -ResY=240 -Windowed -NoLogTimes \
    -ExecutePythonScript="<repo>/scripts/ue59_fluidflux_tensor_oracle.py"
"""

import array
import json
import math
import pathlib
import unreal

OUT_ROOT = pathlib.Path(
    "/Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/port_mounts/oracle-runs/ue59-fluidflux/exports/tensors"
)
OUT_ROOT.mkdir(parents=True, exist_ok=True)

MAPS = [
    ("FluxWaterfallMap", "/Game/FluidFlux/Demo/Maps/FluxWaterfallMap"),
    ("FluxRiverDynamicMap", "/Game/FluidFlux/Demo/Maps/FluxRiverDynamicMap"),
    ("FluxBeachMap", "/Game/FluidFlux/Demo/Maps/FluxBeachMap"),
]

CHECKPOINTS = [0, 1, 10, 60, 120]

SIM_PROPS = [
    "AreaResolution",
    "AreaWorldPixelSize",
    "AreaWorldHeight",
    "AreaWorldSlope",
    "IterationsPerSecond",
    "IterationsPerFrameMax",
    "IterationsAccumulatedMax",
    "SimulationDeltaTime",
    "Gravity",
    "Damping",
    "Friction",
    "VelocityLimit",
    "AccelerationLimit",
    "FluidTransportLimit",
    "OvershootingEdge",
    "OvershootingBlend",
    "EvaporationHeight",
    "FoamShallowDepth",
    "FoamShallowGenerate",
    "FoamWaveGenerate",
    "FoamFadeSpeed",
    "WetmapDryingDelay",
    "WetmapDryingSpeed",
    "SurfaceSmoothing",
    "PreparationStepsCount",
    "IntegrationFloatPrecision",
    "HeightWetFloatPrecision",
]


def safe_prop(obj, name):
    try:
        v = obj.get_editor_property(name)
        if hasattr(v, "x") and hasattr(v, "y"):
            return [int(v.x), int(v.y)] if isinstance(v.x, int) else [float(v.x), float(v.y)]
        if isinstance(v, (int, float, bool, str)):
            return v
        return str(v)
    except Exception:
        return None


def dump_rt_exr(rt, out_path: pathlib.Path) -> dict:
    w = int(rt.size_x)
    h = int(rt.size_y)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    task = unreal.AssetExportTask()
    task.set_editor_property("object", rt)
    task.set_editor_property("filename", str(out_path))
    task.set_editor_property("automated", True)
    task.set_editor_property("prompt", False)
    task.set_editor_property("replace_identical", True)
    ok = bool(unreal.Exporter.run_asset_export_task(task))
    if not ok or not out_path.exists():
        return {"error": "exr export failed", "width": w, "height": h}
    return {
        "file": str(out_path.relative_to(OUT_ROOT)),
        "format": str(rt.get_editor_property("render_target_format")),
        "width": w,
        "height": h,
        "bytes": out_path.stat().st_size,
    }


def dump_rt_f32(world_ctx, rt, out_path: pathlib.Path) -> dict:
    w = int(rt.size_x)
    h = int(rt.size_y)
    colors = unreal.RenderingLibrary.read_render_target_raw(world_ctx, rt, False)
    if colors is None:
        return dump_rt_exr(rt, out_path.with_suffix(".exr"))
    buf = array.array("f")
    mins = [math.inf] * 4
    maxs = [-math.inf] * 4
    sums = [0.0] * 4
    nz = [0] * 4
    for c in colors:
        vals = (float(c.r), float(c.g), float(c.b), float(c.a))
        buf.extend(vals)
        for k, x in enumerate(vals):
            if math.isfinite(x):
                if x < mins[k]:
                    mins[k] = x
                if x > maxs[k]:
                    maxs[k] = x
                sums[k] += x
                if abs(x) > 1e-6:
                    nz[k] += 1
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(buf.tobytes())
    n = max(len(colors), 1)
    return {
        "file": str(out_path.relative_to(OUT_ROOT)),
        "width": w,
        "height": h,
        "texels": len(colors),
        "bytes": out_path.stat().st_size,
        "min": [0.0 if math.isinf(m) else m for m in mins],
        "max": [0.0 if math.isinf(m) else m for m in maxs],
        "mean": [s / n for s in sums],
        "nonzero": nz,
    }


def main():
    actor_sub = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    manifest = {"maps": []}

    for name, map_path in MAPS:
        unreal.log(f"[TensorOracle] Loading {map_path} ...")
        unreal.EditorLoadingAndSavingUtils.load_map(map_path)
        sim = None
        for a in actor_sub.get_all_level_actors():
            if "BP_FluxSimulation" in a.get_class().get_name():
                sim = a
                break
        if sim is None:
            unreal.log_warning(f"[TensorOracle] No BP_FluxSimulation found in {name}")
            continue

        sim.initialize_render_targets()
        sim.initialize_materials()
        sim.initialize_simulation_area()
        sim.initialize_parameters()
        sim.initialize_drying()
        sim.capture_ground_heightmap(True)
        sim.reset_render_targets()
        sim.find_world_modifiers(True)

        props = {p: safe_prop(sim, p) for p in SIM_PROPS}
        loc = sim.get_actor_location()
        rec = {
            "map": name,
            "package": map_path,
            "actor_label": sim.get_actor_label(),
            "actor_class": sim.get_class().get_name(),
            "actor_location_cm": [float(loc.x), float(loc.y), float(loc.z)],
            "properties": props,
            "ground_map": None,
            "checkpoints": [],
        }

        hm_comp = sim.get_editor_property("flux_height_map_component")
        if hm_comp:
            g_rt = hm_comp.get_editor_property("ground_height_map")
            if g_rt:
                rec["ground_map"] = dump_rt_f32(
                    sim, g_rt, OUT_ROOT / name / "ground_height_map.f32"
                )
                unreal.log(f"[TensorOracle] {name} ground_map: {rec['ground_map']}")

        ips = max(int(safe_prop(sim, "IterationsPerSecond") or 120), 1)
        step_dt = 1.0 / float(ips)
        cur_iter = 0

        for target_iter in CHECKPOINTS:
            delta = target_iter - cur_iter
            for _ in range(delta):
                sim.update_time(step_dt)
            cur_iter = target_iter

            tag = f"iter_{target_iter:04d}"
            cp_rec = {
                "target_iterations": target_iter,
                "current_state_frame": safe_prop(sim, "current_state_frame"),
                "current_state_time": safe_prop(sim, "current_state_time"),
                "ping_pong": safe_prop(sim, "ping_pong"),
                "targets": {},
            }
            for rt_prop in [
                "integrate_height_target",
                "integrate_velocity_target",
                "normal_height_ping",
                "normal_height_pong",
            ]:
                try:
                    rt = sim.get_editor_property(rt_prop)
                    if rt:
                        cp_rec["targets"][rt_prop] = dump_rt_f32(
                            sim, rt, OUT_ROOT / name / f"{tag}_{rt_prop}.f32"
                        )
                except Exception as e:
                    cp_rec["targets"][rt_prop] = {"error": str(e)}
            rec["checkpoints"].append(cp_rec)
            ih = cp_rec["targets"].get("integrate_height_target", {})
            unreal.log(
                f"[TensorOracle] {name} {tag}: state_frame={cp_rec['current_state_frame']}, "
                f"ih_max={ih.get('max')}, ih_nz={ih.get('nonzero')}"
            )

        manifest["maps"].append(rec)

    (OUT_ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    unreal.log(f"[TensorOracle] ALL DONE ({len(manifest['maps'])} maps).")


if __name__ == "__main__":
    main()
