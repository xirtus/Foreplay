#!/usr/bin/env python3
"""Verify a local macOS Persona preview from a fresh installed copy."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import plistlib
import socket
import struct
import subprocess
import tempfile
import time


TOOLS = {
    "persona_list_library",
    "persona_add_person",
    "persona_inspect",
    "persona_set_controls",
    "persona_commit",
    "persona_reset_preview",
}
VERSION = "2025-11-25"


def run(*command, data=None, timeout=30):
    result = subprocess.run(
        [str(arg) for arg in command], input=data, capture_output=True, text=True, timeout=timeout
    )
    if result.returncode:
        raise ValueError(result.stderr.strip() or f"{Path(command[0]).name} failed")
    return result.stdout


def request(message_id, method, params=None):
    return {"jsonrpc": "2.0", "id": message_id, "method": method, "params": params or {}}


def release_info(app):
    plist = plistlib.loads((app / "Contents/Info.plist").read_bytes())
    name = plist.get("CFBundleExecutable")
    if not isinstance(name, str) or not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("The app bundle has an invalid executable name")
    binary = app / "Contents/MacOS" / name
    if not binary.is_file() or binary.is_symlink() or not os.access(binary, os.X_OK):
        raise ValueError("The app bundle is missing its executable")
    env = plist.get("LSEnvironment", {})
    if env.get("FOREPLAY_PERSONA_LIVE") != "1":
        raise ValueError("The app bundle does not enable Persona live control")
    studio_id = env.get("FOREPLAY_PERSONA_STUDIO_ID")
    if studio_id is not None and studio_id != plist.get("CFBundleIdentifier"):
        raise ValueError("Persona Studio must use its own bundle ID for workspace preferences")
    for key in ("FOREPLAY_PERSONA_OSC_PORT", "FOREPLAY_PERSONA_MCP_PORT"):
        port = int(env[key])
        if not 1 <= port <= 65_535:
            raise ValueError(f"{key} is outside the port range")
    starter = env.get("FOREPLAY_PERSONA_CHARACTER")
    library = env.get("FOREPLAY_PERSONA_LIBRARY")
    if starter and (not Path(starter).is_file() or Path(starter).suffix.lower() != ".glb"):
        raise ValueError("The configured local starter GLB is missing or invalid")
    if library and not Path(library).is_dir():
        raise ValueError("The configured local character library is missing")
    return plist, binary


def verify_mcp(binary, port, live_catalog):
    queries = [
        request(1, "initialize", {
            "protocolVersion": VERSION,
            "capabilities": {},
            "clientInfo": {"name": "persona-release-smoke", "version": "1"},
        }),
        request(2, "tools/list"),
        request(3, "ping"),
    ]
    if live_catalog:
        queries.append(request(4, "tools/call", {"name": "persona_list_library", "arguments": {}}))
    data = "".join(json.dumps(query) + "\n" for query in queries)
    output = run(binary, "--persona-mcp", port, data=data)
    replies = [json.loads(line) for line in output.splitlines() if line.strip()]
    if len(replies) != len(queries) or any(
        reply.get("id") != query["id"] or reply.get("jsonrpc") != "2.0" or "result" not in reply
        for query, reply in zip(queries, replies)
    ):
        raise ValueError("The packaged MCP process did not answer the full request sequence")

    initialize, catalog, ping = (reply["result"] for reply in replies[:3])
    if initialize.get("protocolVersion") != VERSION or initialize.get("serverInfo", {}).get("name") != "foreplay-persona-live":
        raise ValueError("The packaged MCP process did not identify the Persona live bridge")
    if ping != {}:
        raise ValueError("Unexpected MCP ping response")
    listed = {tool["name"]: tool["inputSchema"] for tool in catalog.get("tools", [])}
    if TOOLS - listed.keys():
        raise ValueError(f"The packaged MCP process omitted tools: {', '.join(sorted(TOOLS - listed.keys()))}")
    required = {
        "persona_add_person": {"character_id"},
        "persona_set_controls": {"target", "revision", "controls"},
        "persona_commit": {"target", "revision"},
        "persona_reset_preview": {"target", "revision"},
    }
    for name, fields in required.items():
        if not fields <= set(listed[name].get("required", [])):
            raise ValueError(f"{name} has an incomplete input schema")
    live = None
    if live_catalog:
        result = replies[3]["result"]
        if result.get("isError"):
            detail = next(
                (message.get("text") for message in result.get("content", []) if message.get("type") == "text"),
                None,
            )
            raise ValueError(detail or "The live preview rejected the library request")
        structured = result.get("structuredContent", {})
        entries = structured.get("characters", [])
        if not entries or any(
            not entry.get("name") or not entry.get("character_id") for entry in entries
        ):
            raise ValueError("The current live preview did not return a usable character library")
        live = len(entries)
    return sorted(listed), live


def available_port(socket_type):
    with socket.socket(socket.AF_INET, socket_type) as endpoint:
        endpoint.bind(("127.0.0.1", 0))
        return endpoint.getsockname()[1]


def call_live(binary, port, tool, arguments=None):
    query = request(1, "tools/call", {"name": tool, "arguments": arguments or {}})
    reply = json.loads(run(binary, "--persona-mcp", port, data=json.dumps(query) + "\n",
                           timeout=60 if tool == "persona_add_person" else 30))
    result = reply.get("result", {})
    if result.get("isError") or not isinstance(result.get("structuredContent"), dict):
        error = next(
            (item["text"] for item in result.get("content", []) if "text" in item),
            "Persona returned no live control state",
        )
        raise ValueError(f"{tool}: {error}")
    return result["structuredContent"]


def selected_call(binary, port, tool, state, **arguments):
    return call_live(binary, port, tool, {"target": state["target"], "revision": state["revision"], **arguments})


def control_value(state, name):
    return next((control["value"] for control in state["controls"] if control["name"] == name), None)


def ready_selection(binary, port, timeout=60, process=None):
    deadline = time.monotonic() + timeout
    previous_target = None
    error = "the bridge did not return a selected character"
    # The first response can precede the viewport's blocking graphics initialization.
    # Wait until the same running selection responds across two frames before editing it.
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise ValueError(f"The installed Persona executable exited with {process.returncode}")
        try:
            selected = call_live(binary, port, "persona_inspect")
        except ValueError as failure:
            error = str(failure)
            previous_target = None
        else:
            target = selected.get("target")
            if target and selected.get("node") and selected.get("source", {}).get("skins", 0) and selected.get("controls"):
                if target == previous_target:
                    return selected
                previous_target = target
            else:
                previous_target = None
        time.sleep(0.35)
    raise ValueError(f"The installed Persona selection did not become ready: {error}")


def osc_preview(binary, port, selected, name, value):
    address = next(control["osc"] for control in selected["controls"] if control["name"] == name).encode("ascii")
    address += b"\0" * (4 - len(address) % 4)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
        sender.sendto(address + b",f\0\0" + struct.pack(">f", value), ("127.0.0.1", selected["osc_port"]))
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            preview = call_live(binary, port, "persona_inspect")
        except ValueError:
            time.sleep(0.05)
            continue
        if preview["has_preview"] and control_value(preview, name) == value:
            return preview
        time.sleep(0.05)
    raise ValueError("The installed Persona workspace did not apply its OSC sample")


def verify_installed_edit(binary, port, initial):
    source = initial["source"]
    blink = next((control for control in initial["controls"] if control["name"] == "face/blink_left"), None)
    if blink is None or blink["value"] != 0 or blink["max"] < 0.5:
        raise ValueError("The installed starter did not expose its neutral left blink control")

    def require(state, value, preview):
        actual = control_value(state, blink["name"])
        if actual != value or state["has_preview"] != preview or state["source"] != source:
            raise ValueError("The installed character edit did not preserve the expected source and control state")

    preview = selected_call(binary, port, "persona_set_controls", initial, controls={blink["name"]: 0.5})
    require(preview, 0.5, True)
    reset = selected_call(binary, port, "persona_reset_preview", preview)
    require(reset, 0, False)
    preview = osc_preview(binary, port, reset, blink["name"], 0.25)
    require(preview, 0.25, True)
    committed = selected_call(binary, port, "persona_commit", preview)
    require(committed, 0.25, False)
    require(call_live(binary, port, "persona_inspect"), 0.25, False)
    return {"name": blink["name"], "initial": 0, "discarded_mcp_preview": 0.5, "committed_osc_preview": 0.25}


def prepare_recovery_scene(binary, workspace, starter):
    original_scene = workspace / "Installer Check.fscn"
    original_scene.write_text(
        '[foreplay_scene name="Persona Installer Check" format=1]\n\n'
        '[node id="1:1" name="Recovery Starter" type="MeshInstance3D" groups=["persona"]]\n'
        f"persona_glb = {json.dumps(str(starter), ensure_ascii=False)}\n"
        "position = Vec3(0.0, 0.89, 0.0)\nscale = Vec3(1.78, 1.78, 1.78)\n",
        encoding="utf-8",
    )
    exported = workspace / "Exported"
    run(binary, "--persona-export-portable", original_scene, exported)
    relocated = workspace / "Relocated"
    exported.rename(relocated)
    copies = list((relocated / "characters").glob("*.glb"))
    if len(copies) != 1 or file_digest(copies[0]) != file_digest(starter):
        raise ValueError("The relocated Persona export did not preserve the original starter")
    return relocated / "Persona.foreplay", copies[0]


def file_digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def verify_installed_recovery(binary, port, selected, edit, asset):
    def check_files():
        if call_live(binary, port, "persona_check_character_files").get("checked_characters") != 1:
            raise ValueError("The installed Persona project did not verify one pinned character")

    check_files()
    original = file_digest(asset)
    missing = asset.with_suffix(".held")
    asset.rename(missing)
    try:
        try:
            check_files()
        except ValueError as error:
            if f'{selected["node"]}: Open Persona document' not in str(error):
                raise
        else:
            raise ValueError("The installed Persona project accepted a missing character")
    finally:
        missing.rename(asset)
    check_files()
    restored = ready_selection(binary, port)
    value = control_value(restored, edit["name"])
    if restored["node"] != selected["node"] or restored["source"] != selected["source"] or restored["has_preview"]:
        raise ValueError("Asset recovery changed the selected character or its rig")
    if value != edit["committed_osc_preview"] or file_digest(asset) != original:
        raise ValueError("Asset recovery changed the committed blink or source bytes")
    return {"missing_file_detected": True, "source_sha256": original, "recovered_control": value}


def verify_installed_roundtrip(binary, port, workspace, initial, edit, starter):
    selected = ready_selection(binary, port)
    if selected["node"] != initial["node"] or selected["source"] != initial["source"]:
        raise ValueError("The edited character changed before export")
    if selected["has_preview"] or control_value(selected, edit["name"]) != edit["committed_osc_preview"]:
        raise ValueError("The installed preview has no committed edit to export")
    exported = workspace / "Exported Studio Scene"
    selected_call(binary, port, "persona_export_scene", selected, path=str(exported))
    relocated = workspace / "Relocated Studio Scene"
    exported.rename(relocated)
    assets = list((relocated / "characters").rglob("*.glb"))
    if len(assets) != 1 or file_digest(assets[0]) != file_digest(starter):
        raise ValueError("The portable export did not preserve the installed starter")
    scene = relocated / "Scene.fscn"
    opened = call_live(binary, port, "persona_open_scene", {"path": str(scene)})
    if Path(opened["opened"]).resolve() != scene.resolve():
        raise ValueError("The installed editor did not reopen and verify the relocated character")
    recovered = verify_installed_recovery(binary, port, initial, edit, assets[0])
    return {"relocated_and_reopened": True, **recovered}, relocated / "Persona.foreplay"


def verify_player_starter(player, project, source):
    output = run(player, "--scene", project, "--headless", "--ticks", "3", timeout=120)
    hydrated = [line.strip() for line in output.splitlines()
                if line.lstrip().startswith("Persona node ") and " revision " in line]
    expected = f': 1 controls, {source["skins"]} source skins, {source["clips"]} source clips'
    if len(hydrated) != 1 or not hydrated[0].endswith(expected) or "Runtime finished: tick=3," not in output:
        raise ValueError("The native Player did not run the moved scene with its character edit")
    return hydrated[0]


def verify_installed_take(binary, port, workspace, selected, starter, baked_take=None):
    left, right = "face/blink_left", "face/blink_right"
    source_controls = {item["name"]: item for item in selected["controls"]}
    if any(name not in source_controls or source_controls[name]["max"] < 0.625 for name in (left, right)):
        raise ValueError("The take check needs a rigged GLB with independent left and right blink controls")
    source_take = {
        "schema": "persona.houdini.control-take/1", "fps": 24, "first_frame": 100,
        "samples": [{left: 0.25, right: 0.0}, {left: 0.5, right: 0.25}],
    }
    take = workspace / "Original blink take.json"
    if baked_take is None:
        original = json.dumps(source_take).encode("utf-8")
    else:
        original = baked_take.read_bytes()
        if json.loads(original) != source_take:
            raise ValueError("The baked take must match the two-frame Houdini blink verification fixture")
    take.write_bytes(original)
    opened = selected_call(binary, port, "persona_open_control_take", selected, path=str(take))
    if opened["control_take"]["frame"] != 100 or (control_value(opened, left), control_value(opened, right)) != (0.25, 0.0):
        raise ValueError("The installed editor did not preview the first authored frame")
    sought = selected_call(binary, port, "persona_seek_control_take", opened, frame=101)
    if sought["control_take"]["frame"] != 101 or (control_value(sought, left), control_value(sought, right)) != (0.5, 0.25):
        raise ValueError("The installed editor did not seek to the second authored frame")
    adjusted = osc_preview(binary, port, sought, left, 0.625)
    recorded = selected_call(binary, port, "persona_record_control_take_frame", adjusted)
    selected = selected_call(binary, port, "persona_reset_preview", recorded)
    exported = workspace / "Exported take scene"
    selected_call(binary, port, "persona_export_scene", selected, path=str(exported))
    relocated = workspace / "Relocated take scene"
    exported.rename(relocated)
    assets = list((relocated / "characters").rglob("*.glb"))
    takes = list((relocated / "takes").glob("*.json"))
    source_digest = file_digest(starter)
    if len(assets) != 1 or file_digest(assets[0]) != source_digest or len(takes) != 1:
        raise ValueError("The recorded take export did not preserve its pinned character and take")
    saved_take = takes[0]
    digest = file_digest(saved_take)
    expected_take = {**source_take, "samples": [source_take["samples"][0], {left: 0.625, right: 0.25}]}
    if saved_take.stem != digest or json.loads(saved_take.read_bytes()) != expected_take or take.read_bytes() != original:
        raise ValueError("The saved take changed a protected value, its input, or the expected content pin")
    if baked_take is not None and baked_take.read_bytes() != original:
        raise ValueError("The supplied baked take changed during Persona import")
    scene = relocated / "Scene.fscn"
    opened_scene = call_live(binary, port, "persona_open_scene", {"path": str(scene)})
    checked = call_live(binary, port, "persona_check_character_files")
    if Path(opened_scene["opened"]).resolve() != scene.resolve() or checked["checked_characters"] != 1:
        raise ValueError("The installed editor did not reopen and verify the relocated take scene")
    selected = call_live(binary, port, "persona_inspect")
    reopened = selected_call(binary, port, "persona_open_control_take", selected, path=str(saved_take))
    frame = selected_call(binary, port, "persona_seek_control_take", reopened, frame=101)
    if (control_value(frame, left), control_value(frame, right)) != (0.625, 0.25):
        raise ValueError("Reopening changed the edited frame or its second blink channel")
    return {
        "source_sha256": source_digest, "take_sha256": digest,
        "input_take_sha256": hashlib.sha256(original).hexdigest(),
        "supplied_take": baked_take is not None,
        "original_take_preserved": True, "relocated_and_reopened": True,
        "take": expected_take,
    }, relocated / "Persona.foreplay", saved_take


def verify_player_recorded_take(player, project, take, source):
    command = [str(player), "--scene", str(project), "--headless", "--ticks", "5"]
    output = run(*command, timeout=120)
    hydrated = [line.strip() for line in output.splitlines() if line.lstrip().startswith("Persona node ")]
    expected = f'{source["skins"]} source skins, {source["clips"]} source clips'
    if len(hydrated) != 1 or not hydrated[0].endswith(expected) or "Runtime finished: tick=5," not in output:
        raise ValueError("Player did not run the moved take scene with its pinned rig and clip")
    original = take.read_bytes()
    try:
        take.write_bytes(original + b" ")
        corrupt = subprocess.run(command, capture_output=True, text=True, timeout=60)
        if corrupt.returncode == 0 or "SHA-256" not in corrupt.stdout + corrupt.stderr:
            raise ValueError("Player did not detect the modified take")
    finally:
        take.write_bytes(original)
    return {"ticks": 5, "character": hydrated[0], "tampered_take_detected": True}


def verify_installed_cast(binary, port, workspace, library):
    entries = call_live(binary, port, "persona_list_library")["characters"]
    paths = {path.stem: path for path in (*library.glob("*.glb"), *library.glob("*/*.glb"))}
    candidates = [entry for entry in entries if entry["name"] in paths]
    if len(candidates) < 2:
        raise ValueError("The cast check needs two distinct GLBs in the configured preview library")
    names = [entry["name"] for entry in candidates[:2]]
    source_digests = {file_digest(paths[name]) for name in names}
    if len(source_digests) != 2:
        raise ValueError("The cast check needs two different source characters")
    for entry in candidates[:2]:
        selected = call_live(binary, port, "persona_add_person", {"character_id": entry["character_id"]})
        if selected["node"] != entry["name"] or selected["source"]["skins"] < 1:
            raise ValueError("The expected rigged library character was not placed")
        selected = ready_selection(binary, port)
    gaze = "face/gaze_down"
    body = "body/waist"
    source = selected["source"]
    preview = selected_call(binary, port, "persona_set_controls", selected, controls={gaze: 0.25, body: 0.125})
    first_commit = selected_call(binary, port, "persona_commit", preview)
    preview = osc_preview(binary, port, first_commit, gaze, 0.75)
    second_commit = selected_call(binary, port, "persona_commit", preview)
    if control_value(second_commit, gaze) != 0.75 or second_commit["has_preview"]:
        raise ValueError("The installed Persona cast did not commit its OSC edit")
    undone = selected_call(binary, port, "persona_undo_commit", second_commit)

    def require_committed(state):
        if state["node"] != names[1] or state["source"] != source or state["has_preview"]:
            raise ValueError("The installed Persona cast changed its selected character or rig")
        if control_value(state, gaze) != 0.25 or control_value(state, body) != 0.125:
            raise ValueError("The installed Persona cast did not retain its committed face and body values")

    require_committed(undone)
    exported = workspace / "Cast Export"
    selected_call(binary, port, "persona_export_scene", undone, path=str(exported))
    target = workspace / "Moved Cast"
    exported.rename(target)
    if not source_digests <= {file_digest(path) for path in (target / "characters").rglob("*.glb")}:
        raise ValueError("The relocated export changed the cast source meshes")
    scene = target / "Scene.fscn"
    opened = call_live(binary, port, "persona_open_scene", {"path": str(scene)})
    if Path(opened["opened"]) != scene:
        raise ValueError("The packaged editor did not open the relocated cast scene")
    require_committed(ready_selection(binary, port))
    # The older preview performed the same validation when opening a scene but
    # returned only its path. Its export has one pin per character node.
    verified = opened.get("checked_characters")
    if verified is None:
        verified = sum(line.startswith("persona_document = ") for line in scene.read_text().splitlines())
    if verified < 2:
        raise ValueError("The new scene is missing imported cast members")
    return {"placed": names, "gaze_after_undo_and_reopen": 0.25, "waist_after_reopen": 0.125,
            "verified_scene_characters": verified, "source_sha256": sorted(source_digests)}, scene


def verify_player_cast(player, scene, count):
    # The debug runtime decodes the complete textured cast before the first tick.
    output = run(player, "--scene", scene, "--headless", "--ticks", "3", timeout=300)
    hydrated = [line.strip() for line in output.splitlines()
                if line.lstrip().startswith("Persona node ") and " revision " in line]
    if len(hydrated) != count or not any("2 controls" in line for line in hydrated):
        raise ValueError("Player did not reopen the relocated cast and its two applied controls")
    return hydrated


def verify_installed_startup(binary, bundle_env, edit_installed, startup_args=("--gui",),
                             recovery_starter=None, cast_library=None, player=None,
                             roundtrip_starter=None, take_starter=None, baked_take=None):
    command_port = available_port(socket.SOCK_STREAM)
    osc_port = available_port(socket.SOCK_DGRAM)
    environment = {key: value for key, value in os.environ.items() if not key.startswith("FOREPLAY_PERSONA_")}
    environment.update(bundle_env)
    environment["FOREPLAY_PERSONA_MCP_PORT"] = str(command_port)
    environment["FOREPLAY_PERSONA_OSC_PORT"] = str(osc_port)
    with (
        tempfile.TemporaryDirectory(prefix="persona-preview-workspace-") as workspace,
        tempfile.TemporaryFile() as launch_log,
    ):
        asset = None
        if recovery_starter is not None or take_starter is not None:
            project, start_asset = prepare_recovery_scene(binary, Path(workspace), recovery_starter or take_starter)
            startup_args = (*startup_args, str(project))
            if recovery_starter is not None:
                asset = start_asset
        process = subprocess.Popen(
            [str(binary), *startup_args], cwd=workspace, env=environment,
            stdin=subprocess.DEVNULL, stdout=launch_log, stderr=subprocess.STDOUT,
        )
        try:
            # A clean install may initialize a software Vulkan pipeline before
            # the round-trip check can issue its first edit.
            startup_timeout = 150 if roundtrip_starter is not None or take_starter is not None else 60
            selected = ready_selection(binary, command_port, timeout=startup_timeout, process=process)
            source = selected["source"]
            edit = verify_installed_edit(binary, command_port, selected) if (
                edit_installed or asset is not None or roundtrip_starter is not None
            ) else None
            receipt = {
                "initial_character": selected["node"],
                "initial_skins": source["skins"],
                "initial_clips": source["clips"],
                "initial_controls": len(selected["controls"]),
                "offline_edit": edit,
            }
            if asset is not None:
                receipt["asset_recovery"] = verify_installed_recovery(binary, command_port, selected, edit, asset)
            if roundtrip_starter is not None:
                roundtrip, roundtrip_project = verify_installed_roundtrip(
                    binary, command_port, Path(workspace), selected, edit, roundtrip_starter,
                )
                receipt["portable_roundtrip"] = roundtrip
            if cast_library is not None:
                cast, cast_scene = verify_installed_cast(binary, command_port, Path(workspace), cast_library)
                receipt["cast_roundtrip"] = cast
            if take_starter is not None:
                take, take_project, take_file = verify_installed_take(
                    binary, command_port, Path(workspace), selected, take_starter, baked_take,
                )
                receipt["take_roundtrip"] = take
        except ValueError as error:
            launch_log.seek(max(0, os.fstat(launch_log.fileno()).st_size - 8192))
            detail = launch_log.read().decode("utf-8", errors="replace").strip()
            if detail:
                raise ValueError(f"{error}\n\nInstalled Persona output\n{detail}") from error
            raise
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        if player is not None and roundtrip_starter is not None:
            roundtrip["player_hydrated"] = verify_player_starter(player, roundtrip_project, source)
        if player is not None and cast_library is not None:
            cast["player_hydrated"] = verify_player_cast(player, cast_scene, cast["verified_scene_characters"])
        if player is not None and take_starter is not None:
            take["player"] = verify_player_recorded_take(player, take_project, take_file, source)
        return receipt


def verify_preview(app, live_catalog, boot_installed=False, edit_installed=False,
                   recover_installed=False, cast_installed=False, player=None, take_starter=None,
                   baked_take=None):
    with tempfile.TemporaryDirectory(prefix="persona-preview-install-") as folder:
        installed = Path(folder) / app.name
        run("ditto", app, installed)
        run("codesign", "--verify", "--deep", "--strict", installed)
        info, binary = release_info(installed)
        env = info["LSEnvironment"]
        starter_dir = installed / "Contents" / "Resources" / "PersonaStarter"
        starter = starter_dir / "Starter.glb"
        if starter_dir.exists():
            with starter.open("rb") as resource:
                if resource.read(4) != b"glTF":
                    raise ValueError("The embedded starter is not a GLB.")
            if not (starter_dir / "LICENSE.txt").is_file():
                raise ValueError("The embedded starter is missing its license file.")
        tools, live = verify_mcp(binary, env["FOREPLAY_PERSONA_MCP_PORT"], live_catalog)
        sculpt = binary.with_name("persona-sculpt")
        if sculpt.exists() and "persona-sculpt checkout" not in run(sculpt, "--help"):
            raise ValueError("The bundled Polymour sculpt command did not open")
        if recover_installed and not starter.is_file():
            raise ValueError("--recover-installed requires an embedded starter")
        if cast_installed and "FOREPLAY_PERSONA_LIBRARY" not in env:
            raise ValueError("--cast-installed requires a configured preview library")
        startup = None
        if boot_installed or edit_installed or recover_installed or cast_installed or take_starter is not None:
            startup = verify_installed_startup(binary, env, edit_installed,
                                                recovery_starter=starter if recover_installed else None,
                                                cast_library=Path(env["FOREPLAY_PERSONA_LIBRARY"]) if cast_installed else None,
                                                player=player, take_starter=take_starter, baked_take=baked_take)
        return {
            "bundle": info["CFBundleIdentifier"],
            "version": info["CFBundleShortVersionString"],
            "test_platform": f"{platform.system()} {platform.machine()}",
            "fresh_install_copy": True,
            "strict_code_signature": True,
            "persona_studio_workspace": "FOREPLAY_PERSONA_STUDIO_ID" in env,
            "external_starter_configured": "FOREPLAY_PERSONA_CHARACTER" in env,
            "embedded_starter": starter.is_file(),
            "external_library_configured": "FOREPLAY_PERSONA_LIBRARY" in env,
            "mcp_tools": tools,
            "live_catalog_count": live,
            "bundled_sculpt_cli": sculpt.exists(),
            "installed_startup": startup,
        }


def verify_disk_image(image, **checks):
    run("hdiutil", "verify", image)
    with tempfile.TemporaryDirectory(prefix="persona-preview-mount-") as folder:
        mount = Path(folder)
        run("hdiutil", "attach", "-readonly", "-nobrowse", "-mountpoint", mount, image)
        try:
            apps = [path for path in mount.glob("*.app") if path.is_dir() and not path.is_symlink()]
            applications = mount / "Applications"
            if len(apps) != 1 or not applications.is_symlink() or applications.readlink() != Path("/Applications"):
                raise ValueError("The Persona disk image must contain an app and an Applications shortcut")
            receipt = verify_preview(apps[0], **checks)
            return {**receipt, "disk_image_verified": True}
        finally:
            run("hdiutil", "detach", mount)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path, help="A Persona preview .app or .dmg")
    parser.add_argument("--live-catalog", action="store_true", help="Also list characters from the matching running preview without changing it")
    parser.add_argument("--boot-installed", action="store_true", help="Launch the fresh installed copy and verify its initial rigged character over local MCP")
    parser.add_argument("--edit-installed", action="store_true", help="Launch the fresh installed copy and verify preview, discard and commit on its starter")
    scenarios = parser.add_mutually_exclusive_group()
    scenarios.add_argument("--recover-installed", action="store_true", help="Open a relocated export, edit it, and recover an intentionally missing character file")
    scenarios.add_argument("--cast-installed", action="store_true", help="Place two rigged library characters, undo once, export and reopen a moved scene")
    scenarios.add_argument("--take-installed", type=Path, metavar="BLINK_STARTER_GLB",
                           help="Record an OSC edit into a take on a rigged GLB and reopen the moved scene")
    parser.add_argument("--baked-take", type=Path, metavar="TAKE_JSON",
                        help="Use the supplied Houdini blink fixture instead of creating it inside the verifier")
    parser.add_argument("--player", type=Path, help="Also verify the cast or take export in this Foreplay Player executable")
    args = parser.parse_args()
    if platform.system() != "Darwin":
        parser.error("The macOS bundle verifier requires a macOS host")
    if args.player is not None and not (args.cast_installed or args.take_installed):
        parser.error("--player requires --cast-installed or --take-installed")
    if args.baked_take is not None and args.take_installed is None:
        parser.error("--baked-take requires --take-installed")
    try:
        checks = dict(live_catalog=args.live_catalog, boot_installed=args.boot_installed,
                      edit_installed=args.edit_installed, recover_installed=args.recover_installed,
                      cast_installed=args.cast_installed, player=args.player.resolve(strict=True) if args.player else None,
                      take_starter=args.take_installed.resolve(strict=True) if args.take_installed else None,
                      baked_take=args.baked_take.resolve(strict=True) if args.baked_take else None)
        if args.artifact.is_dir() and args.artifact.suffix == ".app":
            receipt = verify_preview(args.artifact, **checks)
        elif args.artifact.is_file() and args.artifact.suffix == ".dmg":
            receipt = verify_disk_image(args.artifact, **checks)
        else:
            parser.error("Choose an existing .app bundle or .dmg disk image")
    except (OSError, ValueError, KeyError, TypeError, AttributeError, plistlib.InvalidFileException, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"Persona preview verification failed: {error}\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
