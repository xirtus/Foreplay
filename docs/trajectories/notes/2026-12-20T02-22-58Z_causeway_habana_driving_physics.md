# 2026-12-20T02-22-58Z_causeway_habana_driving_physics

- **Timestamp:** `2026-12-20T02:22:58Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `causeway-native-vehicle-dynamics`
- **Verifier:** `PASS` via `Native fernbank_island targeted tests; foreplay-physics combined_grip_shares; Naga shader validation; packaged --smoke; native --causeway-driving-review at 720p.` (repaired=True)

## Task
Start fixing Causeway driving with a modular local vehicle, realistic visible suspension and steering, and a research-backed path to load transfer, drift, response cards, and deformable panels.

## Context
Foreplay native IslandGameplay and RaycastVehicle. Causeway shared road support; local RainGame Habana donor.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Diagnose the visual float and immediate steering independently from the road renderer.
**Action:**
```
Read the native gameplay and RaycastVehicle paths, compare static spring equilibrium with the chassis floor, inspect the RainGame Blender export.
```
**Observation:**
```
The old safety floor at 0.45 m could hold the chassis above its estimated settled spring position near 0.437 m. The entire rendered car moved as one mesh. The original local RainGame export has four named wheel meshes.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Use the existing spring-damper rig and solve tire demand in one contact frame.
**Action:**
```
Study Pacejka/Besselink transient tire behavior, Gillespie vehicle dynamics, the quarter-vehicle validation paper, and Hindiyeh/Velenis drift studies. Add an opt-in combined-grip policy to RaycastVehicle and link the authored Habana track, radius, and wheelbase into the native rig.
```
**Observation:**
```
The live controller uses rate-limited steering, brake-before-reverse, a lower skid clearance, a longer suspension ray, a level damped chase frame, and a shared per-wheel traction budget.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Preserve existing replay callers while adding independently rendered vehicle parts.
**Action:**
```
Build the native fernbank_island binary, retain the original collect_instances signature for paved replay, and add the modular render path and geometry-derived tire contact shading.
```
**Observation:**
```
The first compile exposed a missed paved replay caller after adding an argument. A compatibility wrapper restored the entry point. Authored hubs, opposite steering, and droop were checked.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Measure yaw reversal directly instead of requiring the heading to retreat while the rack and body are still reversing.
**Action:**
```
Run the native tests and the packaged --causeway-driving-review capture. The cooked-road test checks grounded yaw reversal within 0.6 s. The freeway driver witness records both steering directions, slip, force budget, and contact alignment.
```
**Observation:**
```
Final native run loaded raingame-habana-sedan-glb:/Users/xmacbookm5/Projects/j3games/raingame/public/sedan.glb. It recorded 566 loaded contacts, 4 contacting wheels in the frame, 3.58e-07 m contact-radius residual, and a 0.100 s yaw reversal.
```

## Verifier Notes
The final input, suspension, tire-budget and visual contact gates passed on the native build.
