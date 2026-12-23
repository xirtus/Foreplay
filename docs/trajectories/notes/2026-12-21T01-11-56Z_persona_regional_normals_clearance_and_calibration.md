# 2026-12-21T01-11-56Z_persona_regional_normals_clearance_and_calibration

- **Timestamp:** `2026-12-21T01:11:56Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `persona-secondary-motion`
- **Verifier:** `PASS` via `CARGO_TARGET_DIR=/tmp/persona-offline-wizard.xJd8U2/build-target cargo test --offline --locked -p foreplay-player --lib portable_persona --jobs 2 -- --test-threads 2 && /tmp/persona-normal-budget.pdCQJS/normal-kernel '/Users/xmacbookm5/Projects/persona/Persona-Native-Starter/MHR Regional Motion Comparison/Profiled.glb' && python3 /tmp/persona-cloth-clearance.TanvZL/verify.py '/Users/xmacbookm5/Projects/persona/Persona-Native-Starter/MHR Regional Motion Comparison' && rustfmt --check --edition 2024 --config skip_children=true crates/foreplay-player/src/portable_persona/regional_normals.rs && git diff --check` (repaired=True)

## Task
Advance the Persona integration goal by verifying garment clearance and reducing regional deformation overhead.

## Context
foreplay-player portable Persona, clothed MHR motion comparison, and independent authored cage calibration.

## Trajectory
### Turn 1
**Action:**
```
Inspect face_library::mesh_normals, portable_persona/glb.rs and secondary_motion.rs. Follow up with the garment and calibration owners.
```
**Observation:**
```
The partial deformation path rebuilt every mesh normal and only copied the affected set. Separate clearance and close-up volume checks were executable locally.
```

### Turn 2
**Action:**
```
Add RegionalNormals to portable_persona/regional_normals.rs, bind it at profile staging and use it in post-skin motion. Add exact normal and one-ring preservation test.
```
**Observation:**
```
Each marked normal receives the same incident faces in original triangle order. Unaffected authored normals are left in the staged draw.
```

### Turn 3
**Action:**
```
CARGO_TARGET_DIR=/tmp/persona-offline-wizard.xJd8U2/build-target cargo test --offline --locked -p foreplay-player --lib portable_persona --jobs 2 -- --test-threads 2
```
**Observation:**
```
The first build found E0282 at the independently added transport closure in secondary_motion.rs. Explicit Vec3 types for the residual and displacement repaired it. The final Cargo run passed eight tests, with one unrelated GNM test ignored by default.
```

### Turn 4
**Action:**
```
Compile isolated before and after native scene probes from the Player dependency fingerprints in /tmp/persona-normal-budget.pdCQJS/measure.py.
```
**Observation:**
```
Added the serde dependency and matched the Vec3 annotations in the historical snapshot after the first standalone compile failed. The full debug crowd pass spent most profiled time hashing duplicate geometry. A reduced hashing retry still had no complete before/after pair after several minutes of active CPU work under concurrent builds. Stopped the scratch probe instead of treating the partial data as a frame benchmark.
```

### Turn 5
**Action:**
```
/tmp/persona-normal-budget.pdCQJS/normal-kernel '/Users/xmacbookm5/Projects/persona/Persona-Native-Starter/MHR Regional Motion Comparison/Profiled.glb'
```
**Observation:**
```
Actual clothed MHR primitives used 1,268 affected normals out of 24,033 vertices. Old and new position and normal values matched bitwise. The isolated debug kernel had 30,639.708 us before and 813.750 us after at p50 over 240 alternating runs; timing had concurrent workload noise and excluded pose, uploads and GPU rendering.
```

### Turn 6
**Action:**
```
python3 /tmp/persona-cloth-clearance.TanvZL/verify.py '/Users/xmacbookm5/Projects/persona/Persona-Native-Starter/MHR Regional Motion Comparison'
```
**Observation:**
```
The delegated native clearance gate sampled 181 frames from 721 solver ticks. All three variants had zero triangle crossings and zero inside samples. Shared glute weights preserved 4.301 mm baseline clearance; body-only fell to 1.215 mm. The agent recompiled and reproduced all sampled draw files byte for byte.
```

### Turn 7
**Action:**
```
Read docs/persona/tissue-calibration-receipt.md and port_mounts/persona-tissue-calibration/current/*-check.json from the calibration agent.
```
**Observation:**
```
Current stock failed with 73 displacement rollbacks and 24 mm p99 penetration. The exploratory candidate passed three loads at 0.602%, 0.608%, and 0.585% p95 volume drift with zero rollbacks and p99 penetration. Native current solver modules passed 15 tests. The separate physics module passed 18 and Python reference passed 7.
```

### Turn 8
**Action:**
```
Copy the garment and regional normal receipts to the existing MHR Regional Motion Comparison/Scene Motion subfolder. Update docs/persona/{secondary-motion,integration-megawave}.md.
```
**Observation:**
```
Original GLBs and rigs retained their prior hashes. The section records actual fixture coverage and the release, live cloth and Houdini acceptance gaps.
```

### Turn 9
**Action:**
```
rustfmt --check --edition 2024 --config skip_children=true crates/foreplay-player/src/portable_persona/regional_normals.rs && git diff --check
```
**Observation:**
```
Passed.
```

## Verifier Notes
The targeted deformation and garment gates passed. The close-up stock configuration failed its intended calibration gate. The optimized end-to-end frame budget and matched Houdini capture are still open.
