# 2026-12-20T20-25-06Z_persona_front_profile_face_fit

- **Timestamp:** `2026-12-20T20:25:06Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `super-persona`
- **Verifier:** `PASS` via `python3 -B scripts/verify-persona-face-fit.py "/tmp/persona-face-fit.t2uCkk/persona-face-fit" "$HOME/Projects/persona/Persona-Native-Starter/MHR Full Body Starter - Studio Shorts.glb" "/tmp/persona-face-fit.t2uCkk/verified"` (repaired=True)

## Task
Implement a measured front and profile landmark fitting step with reversible controls and immutable Persona source geometry.

## Context
Foreplay super-persona / foreplay-player, local macOS arm64, clothed MHR starter GLB with 126 joints and 117 authored morphs. No external reference image or provider was used.

## Trajectory
### Turn 1
**Action:**
```
Inspect the original MHR starter GLB JSON and super-persona/src/controls.rs.
```
**Observation:**
```
The selected mesh has 117 authored controls, including 20 MHR head targets; the chosen position targets use glTF sparse accessors.
```

### Turn 2
**Action:**
```
Implement crates/super-persona/examples/persona-face-fit.rs with exact authored control mapping, bounded least squares, calibrated marks, held-out observations, sparse vectors, and pinned source.
```
**Observation:**
```
Initial direct rustc invocation used mismatched cached serde fingerprints and failed trait resolution. Matched the serde artifact to super-persona's actual Cargo dependency hash and recompiled successfully.
```

### Turn 3
**Action:**
```
python3 -B scripts/verify-persona-face-fit.py "/tmp/persona-face-fit.t2uCkk/persona-face-fit" "$HOME/Projects/persona/Persona-Native-Starter/MHR Full Body Starter - Studio Shorts.glb" "/tmp/persona-face-fit.t2uCkk/verified"
```
**Observation:**
```
Passed. Front training RMS 3.98976→0.14903 px, profile 4.48202→0.14795 px. Ten holdouts in each view 4.08013→0.15918 and 4.22606→0.15699 px; maximum weight error 0.01532. Tests verified signed saturation, unauthored-control refusal, digest mismatch, duplicated view calibration, leaked holdout, preserved unrelated nonzero source default, and source byte invariance.
```

### Turn 4
**Action:**
```
target/debug/super-persona create-character and publish-controls in /tmp/persona-face-fit.t2uCkk/relocated, then /tmp/foreplay-persona-player.pHrsTz/player --scene SCENE --headless --ticks 2 for each relocated revision.
```
**Observation:**
```
Player opened original revision zero with 0 face overrides and fitted revision one with all 5 overrides. Both kept the original single skin and clip.
```

### Turn 5
**Action:**
```
PERSONA_FIT_GATE_DIR="/tmp/persona-face-fit.t2uCkk" python3 -B "/tmp/persona-face-fit.t2uCkk/build_metal_fit_gate.py"
```
**Observation:**
```
Real Player module rendered both revisions at matched fixed cameras on Metal. 5874 vertices moved. The below-chest body and the separate shorts kept their vertex positions. Front changed 88274 and profile changed 111858 depth pixels.
```

## Verifier Notes
The exact-source Rust example was compiled against Cargo-built dependencies. The held-out geometry uses synthetic calibrated measurements on the real local MHR rig. Direct automatic photo landmark extraction remains an integration task.
