# 2026-12-21T00-32-06Z_persona_live_shared_motion_preview

- **Timestamp:** `2026-12-21T00:32:06Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `foreplay-persona-native-preview`
- **Verifier:** `PASS` via `CARGO_TARGET_DIR=/tmp/persona-offline-wizard.xJd8U2/build-target cargo test --offline --locked -p foreplay-player --lib secondary_motion_from_polyamour_runs_on_pinned_persona_player_ticks --jobs 2 && /tmp/persona-studio-look-proof/clip-preview-probe/smoke '/Users/xmacbookm5/Projects/persona/Persona-Native-Starter/MHR Regional Motion Comparison' && CARGO_TARGET_DIR=/tmp/persona-offline-wizard.xJd8U2/build-target FOREPLAY_PERSONA_CLIP_FIXTURE='/Users/xmacbookm5/Projects/persona/Persona-Native-Starter/MHR Regional Motion Comparison/Profiled.fscn' cargo test --locked --offline -p foreplay-editor --lib persona_clip_review_draws_published_motion_and_discards_stale_selection --jobs 2 -- --ignored --nocapture && python3 -B scripts/verify-persona-preview.py '/Users/xmacbookm5/Projects/persona/preview/Persona Studio Motion Review Preview.app' --boot-installed` (repaired=True)

## Task
Share the Player secondary-motion path with Persona Live, verify a real paired clothed calibration and exercise the signed native preview.

## Context
Local macOS arm64, Foreplay editor and Player, pinned MHR calibration with four sparse regions, User assets preserved.

## Trajectory
### Turn 1
**Action:**
```
CARGO_TARGET_DIR=/tmp/persona-offline-wizard.xJd8U2/build-target cargo test --offline --locked -p foreplay-player --lib secondary_motion_from_polyamour_runs_on_pinned_persona_player_ticks --jobs 2
```
**Observation:**
```
A retry with matching renderer dependencies passed the focused native Player runtime test. The earlier concurrent compile used an older ImportedImage artifact and reported E0599 for with_packed_metallic_roughness.
```

### Turn 2
**Action:**
```
Add PersonaClipPreview over portable_persona draw and tick paths. Connect Preview clip, Pause and Stop in Persona Live. Share meshes with visible picking, carry the authored groom into the hardware viewport and report the active pose in persona_inspect.
```
**Observation:**
```
The new button stages the selected source in a worker. Preview consumes the same deformation as Player, applies the current authoring snapshot and returns to the normal model view when the selection or controls change.
```

### Turn 3
**Action:**
```
Use Polyamour tissue-attach and SuperPersona create-character to make baseline and profiled copies from the 120 Hz MHR driver. Verify the prior MHR profile and new driver share the exact mesh, nodes, skins, accessor prefix and original binary.
```
**Observation:**
```
Both character revisions are pinned. The four regional profiles are the only differences between the compared GLBs. The original binary and all other JSON fields are byte-equivalent or equal, respectively.
```

### Turn 4
**Action:**
```
/tmp/persona-studio-look-proof/clip-preview-probe/smoke '/Users/xmacbookm5/Projects/persona/Persona-Native-Starter/MHR Regional Motion Comparison'
```
**Observation:**
```
The current Player preview module passed 181 matched samples on Apple Metal. Peak displacement 13.480459 mm, landing response 13.107504 mm, 1,604 changed vertices at peak, 4,183 changed RGB pixels over two levels, exact return to baseline. Indices, UVs, vertex counts and node placement were equal.
```

### Turn 5
**Action:**
```
CARGO_TARGET_DIR=/tmp/persona-offline-wizard.xJd8U2/build-target FOREPLAY_PERSONA_CLIP_FIXTURE='/Users/xmacbookm5/Projects/persona/Persona-Native-Starter/MHR Regional Motion Comparison/Profiled.fscn' cargo test --locked --offline -p foreplay-editor --lib persona_clip_review_draws_published_motion_and_discards_stale_selection --jobs 2 -- --ignored --nocapture
```
**Observation:**
```
The first Editor compile required the error to cross the module boundary through a Result and the test to use egui Context::run_ui. The first test invocation dropped an unapplied TexturesDelta. Clearing that test-only output resolved it. The final Editor test passed against the actual pinned profile and confirmed changed geometry, unchanged project bytes and invalidation on selection change.
```

### Turn 6
**Action:**
```
python3 -B scripts/verify-persona-preview.py '/Users/xmacbookm5/Projects/persona/preview/Persona Studio Motion Review Preview.app' --boot-installed
```
**Observation:**
```
A fresh signed arm64 preview copy opened Profiled with one skin, two authored clips, 119 controls and the verified MCP bridge. The installed motion review package uses the local exterior fixture rather than copying it into the application.
```

### Turn 7
**Action:**
```
Open dev.sexos.foreplay.persona.motion-review via Computer Use, select Secondary motion calibration, and click Preview clip. Call persona_inspect, persona_set_controls and persona_reset_preview through the separately configured local MCP port 17491.
```
**Observation:**
```
Accessibility state showed the clip selected and the Preview clip button. Its post-click snapshot exceeded the Computer Use timeout. The running package reported preview_pose=clip through MCP. A draft 0.25 left blink returned the viewport to rest; discarding it restored left blink 0 and left no preview. The app sample showed time in skinning and normal recomputation during native playback. This is not a release-frame-budget measurement.
```

## Verifier Notes
The tested posture comes from the authored source clip. Scene-root actor response, release performance, and Houdini volume/garment comparisons remain open.
