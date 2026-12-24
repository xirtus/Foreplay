# Houdini parameter maps and takes

Open the Foreplay sandbox, select a person, and enable OSC and MCP. Call `persona_inspect` to read the selected character's control names, ranges, selection token and OSC port. A Humanoit or Tripo import exposes the morphs authored in that source. Check the available controls on the specific character before mapping them.

## Map a Houdini rig

Save a JSON map alongside the .hip file. Each key is a Persona control. A string value sends the corresponding Houdini parameter as-is. A calibrated entry maps the first input value to the first output value and the second input value to the second output value. Outside that interval it holds the nearest endpoint. Reversing either pair reverses the motion.

```json
{
  "schema": "persona.houdini.control-map/1",
  "channels": {
    "face/blink_both": {
      "parameter": "/obj/persona_controls/blink_percent",
      "input": [0, 100],
      "output": [0, 1]
    },
    "body/waist": "/obj/persona_controls/waist_normalized"
  }
}
```

Add the repository's `scripts` folder to Houdini's Python path. From Houdini's Python Shell, load the map with the OSC port shown in Persona and retain the returned cleanup callback.

```python
import persona_houdini_live as persona

disconnect = persona.connect_map("/path/to/Face Map.json", port=17470)
```

The default OSC target follows the current sandbox selection. To pin the signal, pass `target` with the current `persona_inspect` token. A new selection issues a new token. Call `disconnect()` before swapping maps or closing the bridge.

## Bake and replay

Use the saved map to sample an inclusive frame range at the current Houdini frame rate. Each sample records the complete mapped control state, so replay can start from a fresh preview. Sampling calls the parameters at each frame without moving the playhead. Give the take a new filename.

```python
persona.bake(
    persona.load_map("/path/to/Face Map.json"),
    100,
    148,
    "/path/to/Blink and waist.json",
)
```

Replay the original frame cadence from an ordinary terminal. Use the OSC port displayed by the active app.

```sh
python3 scripts/persona_houdini_live.py --port 17470 --replay "/path/to/Blink and waist.json"
```

Replay updates the current preview. You can also open the JSON from **Persona Live → Houdini control take**, scrub its authored frame numbers, or play it at its authored rate. Opening a take checks the selected character's control set. **Apply changes** saves the current values as static scene overrides. **Attach to Player** stores a scene-relative copy and verifies its digest when the scene reopens.

To edit one frame, open a saved scene, pause on the frame, then adjust the person's controls in Persona or through OSC or MCP. **Record current frame** saves the mapped channels to a new take and attaches it in one undoable scene edit. The input take, frame rate, frame numbers and other samples are preserved. Save or export the scene to keep the edited attachment. Discard the temporary preview before exporting through MCP.

An agent can follow the same path with `persona_open_control_take`, `persona_seek_control_take`, and `persona_record_control_take_frame`. Pass the current selection token and revision from the previous reply or `persona_inspect` to each call. Check the `control_take` fields in the reply to confirm the loaded frame. A GNM take using the same schema has already played alongside a body clip in Player. [Player control takes](player-control-takes.md)

## Licensed Houdini acceptance

Use a fresh Houdini scene and a local Persona selection with independent `face/blink_left` and `face/blink_right` controls, such as the MHR starter. In Houdini's Python Shell, replace `osc_port` and `target` with the current `persona_inspect` values. This creates the verification controls in the fresh Houdini scene.

```python
import hou
import persona_houdini_live as persona

osc_port = 17470
target = "paste-current-selection-token"
hou.setFps(24)
probe = hou.node("/obj").createNode("null", "persona_blink_acceptance")
left, right = probe.parm("tx"), probe.parm("ty")
for frame, values in [(100, (0.25, 0.0)), (101, (0.5, 0.25))]:
    for parm, value in zip((left, right), values):
        key = hou.Keyframe()
        key.setFrame(frame)
        key.setValue(value)
        parm.setKeyframe(key)
mapping = {"face/blink_left": left.path(), "face/blink_right": right.path()}
hou.setFrame(100)
disconnect = persona.connect(mapping, port=osc_port, target=target)
```

After Houdini's event loop runs, capture `persona_inspect` at frame 100 and verify left blink 0.25 and right blink 0.0 on the pinned character. Use `hou.setFrame(101)` at the Python Shell and capture the same target again. Verify left blink 0.5 and right blink 0.25 with `has_preview` enabled. Then disconnect, bake from Houdini and run the packaged round trip against that file.

```python
disconnect()
persona.bake(mapping, 100, 101, "/path/to/Houdini blink acceptance.json")
print(hou.applicationVersionString(), hou.frame())
```

```sh
python3 -B scripts/verify-persona-preview.py "/path/to/Persona Studio.app" \
  --take-installed "/path/to/MHR Full Body Starter.glb" \
  --baked-take "/path/to/Houdini blink acceptance.json" \
  --player target/debug/foreplay-player
```

Keep the host build, both live Persona replies and the packaged receipt. The receipt identifies the supplied file by SHA-256 and verifies its original bytes, both authored frames, the recorded OSC edit, relocated reopening in Editor and Player, and rejection of a tampered Player take. The Houdini build and live replies establish the host portion of the gate. [Houdini event callbacks](https://www.sidefx.com/docs/houdini/hom/hou/ui.html#addEventLoopCallback) · [Frame-aware parameter evaluation](https://www.sidefx.com/docs/houdini/hom/hou/Parm.html#evalAtFrame)

The regression test uses mocked Houdini parameters and callbacks and sends actual OSC datagrams over loopback. A separate macOS run supplied a take exported by the bridge with mocked host parameters. The signed Editor round trip and native Player checks passed on that file. The local macOS installation paths and the connected Debian test host had no Houdini runtime. An installed Houdini UI with a license is still required to collect the host observations. [Native verification receipt](../../port_mounts/persona-houdini-baked-take-verification/Native%20receipt.json)

```sh
python3 -B -m unittest -v scripts.test_persona_houdini_live
```
