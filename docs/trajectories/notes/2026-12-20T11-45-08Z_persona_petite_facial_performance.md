# 2026-12-20T11-45-08Z_persona_petite_facial_performance

- **Timestamp:** `2026-12-20T11:45:08Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `rust-persona-facial-animation`
- **Verifier:** `PASS` via `cargo build --offline --locked -p foreplay-editor --bin foreplay-editor; cargo test --offline --locked -p foreplay-editor --lib persona_studio::source_intake; git diff --check; python3 /tmp/verify_petite_facial_performance.py` (repaired=False)

## Task
Add a gaze shift, blink, and subtle smile to Petite 01’s existing head turn in Persona and capture front and profile in motion.

## Context
Foreplay Editor Persona source intake, Humanoit Petite face study GLB and native Metal preview.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** The local source contains coordinated eye and eyelid targets that can drive the performance directly.
**Action:**
```
uv run --offline --with numpy python /tmp/blink_gaze_probe.py
```
**Observation:**
```
Both eye targets pivot coherently. Authored lash and body blink targets follow each other through full closure.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Use the native Humanoit smile delta on the edited Petite shape to preserve the character’s identity and keep the lips, cheeks, and chin coordinated.
**Action:**
```
Run cook-persona-smile-oracle.mjs and measure-persona-smile-oracle.mjs in /tmp/persona-humanoit-import-audit using the installed Humanoit Companion packages. Compare derivative accessors and GLB payload with the original.
```
**Observation:**
```
Petite - performance study.glb preserves all original 63,298,120 payload bytes, scene objects, and morph defaults. Appended one zero-default target with 56,742 finite position deltas. Native smile evaluated with smile 0.56, lip contact 0.16, squint 0.06, and jaw opening 0.028.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Shift attention through the blink, then resolve into the smile. Use the head rig’s existing turn and neutral eye framing in both views.
**Action:**
```
Add source_intake/performance.rs and performance/smile.rs, wire Source Intake controls and --persona-source perform:FRAME. Run cargo build --offline --locked -p foreplay-editor --bin foreplay-editor and cargo test --offline --locked -p foreplay-editor --lib persona_studio::source_intake.
```
**Observation:**
```
Build and 13 tests passed. Native smile peaks at weight 0.58. Renderer kept the existing dense groom, using an asset-specific closed-lip deformation only when a compatible earlier source lacks the native smile.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Render matching frames from both angles and include a half-speed replay to make the blink and cheek movement readable.
**Action:**
```
uv run --offline --with pillow /tmp/petite_performance_capture.py probe --source "$perf_capture/Petite - performance study.glb" followed by the same harness in finish mode. Inspect native neutral, gaze, blink and smile keyframes. Verify with ffprobe and ffmpeg -v error -xerror -i <MP4> -f null -.
```
**Observation:**
```
72 native images use the same pose in both cameras. Both eyes close at frame 15 while the smile is below half of peak, and the lips remain together in the peak smile frame. Video decoded cleanly at 1060×590, 24 fps, 108 frames, 4.50 seconds.
```

## Verifier Notes
13 tests passed, 72 matched native images, source morph and original data verified, MP4 decoded cleanly.
