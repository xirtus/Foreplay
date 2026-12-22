# SPDX-License-Identifier: GPL-3.0-only
"""
Mac Metal UE 5.9 Live Visual Reference Capturer for FluidFlux.

Opens each FluidFlux showcase map in UE 5.9 Metal, lets shaders & SWE fluid settle,
and captures 1280x720 reference PNGs + exact camera/PlayerStart metadata into:
  port_mounts/oracle-runs/ue59-fluidflux/captures/

Run via:
  "/Users/Shared/Epic Games/UE_5.9/Engine/Binaries/Mac/UnrealEditor" \
    "<repo>/port_mounts/oracle-runs/ue59-fluidflux/FluidFluxOracle.uproject" \
    -Unattended -NoSplash -NOSOUND -ResX=1280 -ResY=720 -Windowed \
    -ExecutePythonScript="<repo>/scripts/ue59_mac_fluidflux_capture.py"
"""

import json
import os
import pathlib
import unreal

CAP_DIR = pathlib.Path(
    "/Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/port_mounts/oracle-runs/ue59-fluidflux/captures"
)
CAP_DIR.mkdir(parents=True, exist_ok=True)

MAPS = [
    ("FluxWaterfallMap", "/Game/FluidFlux/Demo/Maps/FluxWaterfallMap"),
    ("FluxCoastlineMap", "/Game/FluidFlux/Demo/Maps/FluxCoastlineMap"),
    ("FluxBeachMap", "/Game/FluidFlux/Demo/Maps/FluxBeachMap"),
    ("FluxRiverDynamicMap", "/Game/FluidFlux/Demo/Maps/FluxRiverDynamicMap"),
]


class CaptureRunner:
    def __init__(self):
        self.idx = 0
        self.stage = "load"
        self.wait_ticks = 0
        self.meta = []
        self.handle = unreal.register_slate_post_tick_callback(self.on_tick)

    def finish(self):
        if self.handle:
            unreal.unregister_slate_post_tick_callback(self.handle)
            self.handle = None
        (CAP_DIR / "oracle_meta.json").write_text(json.dumps(self.meta, indent=2))
        unreal.log(f"[FluidFluxCapture] ALL DONE ({len(self.meta)} maps). Exiting editor.")
        unreal.SystemLibrary.quit_editor()

    def on_tick(self, delta_time):
        if self.idx >= len(MAPS):
            self.finish()
            return

        name, map_path = MAPS[self.idx]

        if self.stage == "load":
            unreal.log(f"[FluidFluxCapture] Loading {map_path} ...")
            unreal.EditorLoadingAndSavingUtils.load_map(map_path)
            # Position editor viewport camera at PlayerStart (or first CameraActor)
            actor_sub = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
            level_sub = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
            cam_loc = unreal.Vector(0, 0, 300)
            cam_rot = unreal.Rotator(0, 0, 0)
            found = "default"
            for act in actor_sub.get_all_level_actors():
                cls = act.get_class().get_name()
                if cls == "PlayerStart":
                    cam_loc = act.get_actor_location() + unreal.Vector(0, 0, 90)
                    cam_rot = act.get_actor_rotation()
                    found = f"PlayerStart:{act.get_actor_label()}"
                    break
            level_sub.set_level_viewport_camera_info(cam_loc, cam_rot)
            # Enable realtime viewport so FluidFlux SWE & Niagara simulate
            try:
                unreal.EditorLevelLibrary.editor_set_game_view(True)
            except Exception:
                pass
            self.cur_meta = {
                "map": name,
                "path": map_path,
                "camera_source": found,
                "ue_loc_cm": [float(cam_loc.x), float(cam_loc.y), float(cam_loc.z)],
                "ue_rot_deg": [float(cam_rot.pitch), float(cam_rot.yaw), float(cam_rot.roll)],
            }
            self.wait_ticks = 90  # let shaders/SWE/Niagara tick ~90 frames
            self.stage = "wait"
            return

        if self.stage == "wait":
            # Keep waiting while shader compilation is running
            try:
                if unreal.AssetCompilingManager.get().get_num_remaining_assets() > 0:
                    return
            except Exception:
                pass
            self.wait_ticks -= 1
            if self.wait_ticks <= 0:
                out_png = str(CAP_DIR / f"ue59_{name}.png")
                unreal.log(f"[FluidFluxCapture] Capturing {out_png} ...")
                self.cur_meta["file"] = out_png
                self.meta.append(self.cur_meta)
                unreal.AutomationLibrary.take_high_res_screenshot(1280, 720, out_png)
                self.wait_ticks = 20
                self.stage = "post_shot"
            return

        if self.stage == "post_shot":
            self.wait_ticks -= 1
            if self.wait_ticks <= 0:
                self.idx += 1
                self.stage = "load"


_RUNNER = CaptureRunner()
