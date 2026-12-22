# 2026-12-20T20-25-00Z_rainline_601_persistent_mud_drive

- **Timestamp:** `2026-12-20T20:25:00Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `rust-vehicle-physics`
- **Verifier:** `PASS` via `python3 /tmp/build-contact-trail-native-drive.py and Python receipt/checkpoint/telemetry assertions over /tmp/rainline-contact-trail-direct-proof/graded-entrance` (repaired=True)

## Task
Drive the RainGame 601 over Rainline mud, capture ruts and skids, demonstrate water collection and traction change, then physically leave, reload and drive back over the same persistent marks.

## Context
Foreplay fp-engine, foreplay-player Rainline native proof. The shared contact-trail state and rendering have separate source owners. The test uses the existing RainGame model, native Foreplay tire solver, Rainline terrace, and a graded lower transit entrance.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Read the authored wheel geometry before building a measurable native tire test. Use paired force/load measurements because route height and wheel load can both change between passes.
**Action:**
```
Add crates/foreplay-player/src/bin/rainline/contact_trail/drive.rs using the RainGame 601 GLB wheel nodes, native Vehicle::with_spec, and gameplay wheel patch telemetry at 120 Hz.
```
**Observation:**
```
The axle nodes give 0.632 m half-track, 1.010 m half-wheelbase and approximately 0.282 m tire radius. Contacts provide force, load, point and per-tick slip work.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** The old timber centerline carries deep wear from its previous vehicle proof. Test the firmer part of the same authored terrace while avoiding an artificial body teleport.
**Action:**
```
Compare lateral path offsets with python3 /tmp/build-contact-trail-native-drive.py; move the path to +0.82 m after a gradual transition and use a service-brake park at station 12.10 before reversing.
```
**Observation:**
```
The midline cross-axled. The positive-offset run completed physical stamping and left the cache window, but the ungraded approach cross-loaded the 601 on return at station 0.3 despite forward gear and full throttle.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** A short normal-grade approach resolves the measured diagonal wheel load without replacing the native test surface. Ease the reverse speed just before the window edge.
**Action:**
```
Grade only the Rainline approach in drive::base_height with a continuous taper, make the renderer sample the same function, preserve native test geometry beyond z=30 m, and rerun python3 /tmp/build-contact-trail-native-drive.py.
```
**Observation:**
```
A direct native build using the Rainline sources and cached Cargo externs passed. It drove out 11.006 m on one axis, reopened the checkpoint from disk, reproduced the 65,536-texel cache exactly and accumulated 806 loaded contacts on the restored wet marks while driving back.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Check the evidence independently of the render and distinguish rain-active cells from the entire checkpoint.
**Action:**
```
Run Python assertions over /tmp/rainline-contact-trail-direct-proof/graded-entrance/drive-receipt.json, trail-checkpoint.json and wheel-telemetry.csv.
```
**Observation:**
```
114 physical tire stamps across four wheels, 42.5 mm rut, 22.5 mm pooled water, zero water on nearby unworn control, 3,274 canonical cells and 10,872 telemetry rows. Water ledger residual 3.46945e-18 m³. Fourteen same-position, same-load tire pairs measured 0.42844 to 0.31591 force/load.
```

## Verifier Notes
Diagnostic native build regenerated from the current drive source, with the same selected 0.82 m offset and added progress logging. Used actual Rainline source, RainGame assets and cached engine dependencies. The root task conducts the final stock Cargo build and renders.
