# Play Persona control takes in Foreplay Player

Foreplay Player can sample the same `persona.houdini.control-take/1` file used by Persona Live. This includes takes written by the Houdini bridge and by the local GNM converter. Store the take beside the scene or in a subfolder and pin the SHA-256 of its exact JSON bytes.

In the Editor, open a saved scene, select a Persona character, and use **Houdini control take → Open take**. Scrub or play to check the controls. **Attach to Player** copies the exact take into the scene’s `takes` folder and attaches its digest and loop setting as one undoable edit. **Preview attached take** opens the checked copy after reopening the scene. **Export scene with characters** copies both the pinned character history and the verified take. The original take stays at its import path.

```ini
persona_document = "Characters/Actor.persona.json"
persona_document_revision = 2
persona_clip = "Persona forearm check"
persona_clip_loop = true
persona_take = "Takes/Dialogue.json"
persona_take_sha256 = "<64 lowercase hexadecimal characters>"
persona_take_loop = false
```

All paths are relative to the scene folder. Move the folder with the take, character document, its revision records, and its source GLB. Player verifies the pinned revision and GLB separately from the take digest. An edited take needs a new digest.

Each take channel is sampled at its recorded rate, starting at the first recorded frame when scene time is zero. The recorded frame number remains a label. Values hold until the next sample. The default holds the last sample after playback ends. Looping gives every sample its full frame interval before it returns to the first. The skeletal clip has its own timing and loop setting.

Take channels override the resolved published controls and scene overrides during playback. Other controls keep their saved values. Player matches morph channels on the source GLB and clamps weights to their authored ranges. It also supports the existing `body/height` and `body/waist` controls. Morphs apply before skinning, so the same instance can run a skeleton clip and a control take together.

## Verify

```sh
cargo test -p foreplay-player --lib portable_persona
FOREPLAY_PERSONA_TAKE_GLB="/path/to/rigged/Tina-or-Halloween.glb" \
FOREPLAY_PERSONA_TAKE_JSON="/path/to/gnm-generated-take.json" \
  cargo test -p foreplay-player --lib portable_gnm_fixture -- --ignored --nocapture
```

The local fixture uses a saved GNM mapper take and an authored MetaHuman export with its native forearm clip. A Houdini session is a separate host-level verification.
