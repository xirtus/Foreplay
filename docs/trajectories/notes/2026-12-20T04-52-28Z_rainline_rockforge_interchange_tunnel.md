# 2026-12-20T04-52-28Z_rainline_rockforge_interchange_tunnel

- **Timestamp:** `2026-12-20T04:52:28Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `rust-native-road-and-terrain`
- **Verifier:** `PASS` via `python3 /tmp/check-rainline-bound-tunnel.py && python3 /tmp/check-rainline-tunnel-drive.py` (repaired=True)

## Task
Carve the Rainline north collector into a genuine RockForge tunnel and drive both road families completely through the bore.

## Context
Foreplay Rainline interchange fixture, RockForge bound Gneiss carve with separate Causeway road support, native Rapier raycast wheel replay.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** The native bound carve can cut a bounded Rainline patch with the same boundary samples as the surrounding map. Keeping the Causeway deck separate retains its existing contact authority.
**Action:**
```
Create crates/foreplay-player/src/bin/rainline/interchange/tunnel.rs and carve a 28 m by 72 m terrain-grid patch using carve_bound_terrain_surface. Ray-test the positions at both portals, across the lane interiors, and above the capture viewpoint.
```
**Observation:**
```
The installed carved patch contained 418,314 triangles with 5.956 m minimum headroom, 6.450 m clear wall distance from center, and 3.378 m clearance above the interior camera.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** The main collector route ends before the north portal. The tunnel-only replay can extend that route using the already-cooked support mesh and retain a finish reserve for the front axle.
**Action:**
```
Extend the optional collector centerline to z=199.9 in crates/foreplay-player/src/bin/interchange_drive/replay.rs; constrain the finish reserve to 1.65 m and add approach and exit gates. Confirm the exit station with RockForge rays from z=193.25 through the open-end check at z=198.
```
**Observation:**
```
The six regular interchange reports matched the ordinary replay. The existing collector overpass checkpoint matched exactly. The new replay captured the south approach, interior, and north exit with four loaded wheels throughout.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** A standalone Rust check needs one coherent Cargo dependency graph when reusing cached rlibs, especially where several builds carry different feature sets for Bevy Math.
**Action:**
```
Match each linked crate to the metadata in the terrain fingerprint and run python3 /tmp/check-rainline-bound-tunnel.py plus python3 /tmp/check-rainline-tunnel-drive.py.
```
**Observation:**
```
Both harnesses exited 0. The drive harness passed two tests, including highway, freeway, and a rotated freeway survey. Both default-pose routes logged 63.19 km/h approaching, 61.47 km/h in the bore, and 61.26 km/h exiting. Final loaded axle stations were z=199.561 m at default pose and z=199.559 m under rotation; contact error stayed within 0.004 mm.
```

## Verifier Notes
The two commands were individually observed to exit 0 after matching one cached Cargo fingerprint graph. The focused harnesses use actual native RockForge and Rapier code, with environment preview rendering checked by the project capture pipeline.
