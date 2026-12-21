# 2026-12-19T01-33-36Z_persona_model_look

- **Timestamp:** `2026-12-19T01:33:36Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `rust-character-art-and-editor`
- **Verifier:** `PASS` via `cargo test --locked -q -p foreplay-editor --test persona_face_studio && cargo test --locked -q -p foreplay-persona --all-targets` (repaired=True)

## Task
Build an original Rust face library of three symmetrical, athletic model identities. Integrate with Persona Studio, benchmark neutral, blink, smile and jaw open against MetaHuman reference behavior, review renders and revise the uncanny first pass.

## Context
fp-engine, foreplay-persona, foreplay-render, foreplay-editor, local Fab packages and MIT OpenRigLogic. MHR topology and blendshape data are Apache 2.0.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Establish the reference identity and find a licensed basis suitable for original sculpts.
**Action:**
```
REA inspect_artifact on halloween.mhpkg; inspect and download Meta MHR v1.2.2 assets.zip; run Blender background FBX inspection
```
**Observation:**
```
REA evidence ev_0196a50c295dc84d7c5f33172769dc4637858fdefcc58ed952f3403c908bf906. MHR lod0.fbx has 73,639 positions, one mesh, 118 shape keys, and Apache 2.0 release license.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Prepare an indexed bust with neutral shape and pose data for Rust.
**Action:**
```
Blender -b -t 4 --python scripts/cook_persona_face_basis.py -- /tmp/persona-face-authoring.JzB7St/assets/lod0.fbx crates/foreplay-persona/data/mhr-face/bust.pfb
```
**Observation:**
```
Cooked 26,129 positions, 52,078 triangles and 15 shape keys. Added original Dario, Ellis and Malik morph recipes and runtime deformation in face_library.rs.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Measure reference expression geometry under the same render conditions as Persona.
**Action:**
```
c++ -std=c++20 -Wall -Wextra -Werror -O2 scripts/persona_riglogic_mesh.cpp with OpenRigLogic 13.5.2; evaluate MC Tina dependency SKM_Face_DNA.dna
```
**Observation:**
```
Neutral, blink, smile and jaw-open posed meshes each had 33,845 positions and 64,094 triangles. Foreplay used a fixed reference translation, pose-camera frame and clay material for 16 comparison panels.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Review actual GPU renders for pose artifacts.
**Action:**
```
cargo run --locked -p foreplay-render --example persona_face_board -- port_mounts/persona-face-pass-a, then pass-b, pass-c, and pass-d
```
**Observation:**
```
Pass A showed protruding globes and weak blinks. Recessed eyes and bound lashes to posed vertices. Pass B showed floating teeth and pass C had dark marks from a mouth classifier. Measured lip vertex anchors, fitted enamel to neutral and posed lips, and removed the failed mouth split after pass D found no valid triangles.
```

### Turn 5
**Reasoning Summary (CoT-Proxy):** Incorporate the user's more symmetrical editorial model direction with original material reference.
**Action:**
```
Generate one original ImageGen casting contact sheet; resize with sips; add the masked photo material projection, relaxed eyelid pose, athletic shoulder shaping, and individual grooms
```
**Observation:**
```
Bundled 226,355-byte surface-reference.jpg. The projection is restricted to frontal skin and uses matched original fictional subjects. The final preview uses the corneal shader, less saturated lighting, softer lashes, adjusted pigment, dark crew necks, and distinct hair contours.
```

### Turn 6
**Reasoning Summary (CoT-Proxy):** Connect and verify the live editor texture path.
**Action:**
```
Dispatch SetFaceIdentity through PersonaMcpSession; run cargo test --locked -q -p foreplay-editor --test persona_face_studio
```
**Observation:**
```
The full editor lib-test initially failed in unrelated spreadsheet and causal-strip tests. The targeted fixture recovered from egui's nested image-delta layout and its required clear call. A temporary workspace import failure in gameplay cleared in the shared checkout. The focused test passed, confirming undo/redo, blink weights and a 384-by-384 live texture.
```

### Turn 7
**Reasoning Summary (CoT-Proxy):** Verify release-candidate visuals and the Rust library.
**Action:**
```
cargo run --locked -p foreplay-render --example persona_face_board -- port_mounts/persona-model-look /tmp/persona-face-authoring.JzB7St/reference-poses-d && cargo test --locked -q -p foreplay-editor --test persona_face_studio && cargo test --locked -q -p foreplay-persona --all-targets
```
**Observation:**
```
Rendered 12 final shaded portraits and a 16-panel clay comparison. Studio test passed and all 72 Persona tests passed. ffmpeg readback confirmed each pose changed pixels and verified neutral lineup 1560x520, shaded board 2080x1560 and clay board 2080x2080. Head-and-shoulders models remain visually stylized and lack matched GTA or UE beauty renders.
```

## Verifier Notes
One live Studio integration test and 72 Persona tests passed after final code edits. C++ reference extraction and all final captures completed.
