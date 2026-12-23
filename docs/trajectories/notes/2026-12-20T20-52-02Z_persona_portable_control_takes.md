# 2026-12-20T20-52-02Z_persona_portable_control_takes

- **Timestamp:** `2026-12-20T20:52:02Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `foreplay-player`
- **Verifier:** `PASS` via `PERSONA_PERFORMANCE_PROJECT="/Users/xmacbookm5/Projects/persona/metahuman/MC Tina - Persona Performance Scene" PERSONA_PERFORMANCE_CAPTURE="/tmp/persona-portable-take.YFJ8U6" "/tmp/persona-portable-take.YFJ8U6/player_take_visual_gate" authored_tina_performance_scene_renders_on_metal --ignored --nocapture` (repaired=True)

## Task
Play portable Persona control takes over pinned character documents, scene overrides, and authored skeletal animation.

## Context
Mac arm64. Shared super-persona ControlTake envelope and Foreplay Player portable renderer. Read-only authored MC Tina GLB and saved GNM synthetic mapper fixture. No Houdini host was used.

## Trajectory
### Turn 1
**Action:**
```
Read the existing Persona take envelope, portable character document resolver, Player stage path, and skeletal animation sampling.
```
**Observation:**
```
Player pre-applied authored shapes while staging captured GLB transforms. Sampled takes needed an independent runtime layer for sparse local-space deltas and the existing waist/height controls.
```

### Turn 2
**Action:**
```
Add super-persona/src/control_take.rs and Player portable_persona take loading, runtime layering, regression and fixture tests.
```
**Observation:**
```
Implemented scene-relative take path, exact SHA-256, held samples, independent looping, scene/document overrides, per-take dynamic sparse morphs before skinning, and existing waist/height behavior.
```

### Turn 3
**Action:**
```
FOREPLAY_PERSONA_TAKE_GLB="$HOME/Projects/persona/metahuman/MC Tina - Persona Skin Preview/MC Tina - Authored Skin GLB.glb" FOREPLAY_PERSONA_TAKE_JSON=/tmp/persona-gnm-fixture.VvF2cE/take-acceptance/persona-take.json python3 -B "/tmp/persona-portable-take.YFJ8U6/build.py" "/tmp/persona-portable-take.YFJ8U6"
```
**Observation:**
```
After pinning compatible cached dependencies and compiling only the exact control/character shared submodules used by Player, five synthetic/regression tests and one actual fixture passed. GNM jaw/blink frames moved 21,714 and 16,421 vertices respectively at the same skeletal clip times. Lower body geometry matched the independently playing source clip exactly.
```

### Turn 4
**Action:**
```
Create a local copy of "/Users/xmacbookm5/Projects/persona/metahuman/MC Tina - Persona Performance Scene" with a retimed 72-frame study, the byte-exact original three-frame GNM take, a pinned revision, and scene-relative content-addressed sidecars. Run the exact-source Player delivered-scene Metal test.
```
**Observation:**
```
The delivered files loaded with two source skins, two source clips, pinned revision 1 and independent authored forearm playback. On Metal the matched jaw and blink frames changed 44,698 and 12,321 depth pixels. Copied the neutral, jaw and blink renders into previews/. The source GLB SHA-256 and original take SHA-256 remained exact.
```

## Verifier Notes
Exact-source Player portable module against compatible Cargo-built renderer/dependencies; default regression and actual fixture tests also passed. Real Houdini and product platform qualification are separate.
