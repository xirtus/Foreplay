"""Capture clean Cinematic native Mac UE 5.9 Metal SM6 oracle screenshots after real-time simulation warmup."""
import os
import unreal

EYE_X = float(os.environ["FF_EYE_X"])
EYE_Y = float(os.environ["FF_EYE_Y"])
EYE_Z = float(os.environ["FF_EYE_Z"])
TGT_X = float(os.environ["FF_TGT_X"])
TGT_Y = float(os.environ["FF_TGT_Y"])
TGT_Z = float(os.environ["FF_TGT_Z"])
WAIT_SECS = float(os.environ.get("FF_WAIT_SECS", "45.0"))
MAP_NAME = os.environ["FF_MAP_NAME"]

state = {
    "frame": 0,
    "sim_time": 0.0,
    "shot_taken": False,
    "shot_frame": 0,
    "cam_set": False,
    "world": None,
}


def _find_game_world():
    if state["world"] is not None:
        return state["world"]
    for path in (
        f"/Game/FluidFlux/Demo/Maps/{MAP_NAME}.{MAP_NAME}",
        f"/Game/FluidFlux/Demo/Maps/UEDPIE_0_{MAP_NAME}.{MAP_NAME}",
    ):
        w = unreal.find_object(None, path)
        if w is not None:
            state["world"] = w
            return w
    return None


def _look_rot():
    eye = unreal.Vector(EYE_X, EYE_Y, EYE_Z)
    tgt = unreal.Vector(TGT_X, TGT_Y, TGT_Z)
    return unreal.MathLibrary.find_look_at_rotation(eye, tgt)


def _tick(delta_time):
    state["frame"] += 1
    state["sim_time"] += min(float(delta_time), 0.1)
    f = state["frame"]
    world = _find_game_world()
    if world is None:
        return

    pc = unreal.GameplayStatics.get_player_controller(world, 0)
    if pc is None:
        return

    eye = unreal.Vector(EYE_X, EYE_Y, EYE_Z)
    rot = _look_rot()

    if not state["cam_set"] and f >= 8:
        state["cam_set"] = True
        for c in (
            "r.TextureStreaming 0",
            "sg.ViewDistanceQuality 4",
            "sg.ShadowQuality 4",
            "sg.GlobalIlluminationQuality 4",
            "sg.ReflectionQuality 4",
            "sg.PostProcessQuality 4",
            "sg.TextureQuality 4",
            "sg.EffectsQuality 4",
            "sg.FoliageQuality 4",
            "r.ScreenPercentage 100",
            "DisableAllScreenMessages",
        ):
            unreal.SystemLibrary.execute_console_command(world, c, pc)
        pawn = pc.get_controlled_pawn()
        if pawn is not None:
            pawn.set_actor_hidden_in_game(True)
            pawn.set_actor_enable_collision(False)
            pawn.set_actor_location(eye, False, True)
            mc = pawn.get_component_by_class(unreal.CharacterMovementComponent)
            if mc is not None:
                mc.set_movement_mode(unreal.MovementMode.MOVE_FLYING)
        pc.set_control_rotation(rot)

    if f == 12:
        unreal.SystemLibrary.execute_console_command(world, "ToggleDebugCamera", pc)
    if f in (15, 20):
        dcc = unreal.GameplayStatics.get_player_controller(world, 0)
        if dcc is not None:
            if f == 15:
                try:
                    dcc.toggle_display()
                except Exception:
                    pass
                try:
                    dcc.set_editor_property("bShowDisplayInfo", False)
                except Exception:
                    pass
            dcc_pawn = dcc.get_controlled_pawn()
            if dcc_pawn is not None:
                dcc_pawn.set_actor_location_and_rotation(eye, rot, False, True)
            dcc.set_control_rotation(rot)
            unreal.SystemLibrary.execute_console_command(world, "ShowFlag.HUD 0", dcc)
            unreal.SystemLibrary.execute_console_command(world, "DisableAllScreenMessages", dcc)

    if state["sim_time"] >= WAIT_SECS and not state["shot_taken"]:
        state["shot_taken"] = True
        state["shot_frame"] = f
        dcc = unreal.GameplayStatics.get_player_controller(world, 0) or pc
        unreal.log(f"[OracleShot] {MAP_NAME} t={state['sim_time']:.1f}s frame={f} -> HighResShot 1280x720")
        unreal.SystemLibrary.execute_console_command(world, "HighResShot 1280x720", dcc)

    if state["shot_taken"] and f >= state["shot_frame"] + 25:
        dcc = unreal.GameplayStatics.get_player_controller(world, 0) or pc
        unreal.SystemLibrary.quit_game(world, dcc, unreal.QuitPreference.QUIT, True)


_handle = unreal.register_slate_post_tick_callback(_tick)
