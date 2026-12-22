# 2026-12-20T05-41-13Z_fernbank_level_and_wingsuit_review

- **Timestamp:** `2026-12-20T05:41:13Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `rust-game-engine`
- **Verifier:** `PASS` via `./target/debug/deps/foreplay_showcase-815954fd74f189bb play::world::tests::glass_tunnel_is_dry_inside_and_solid_outside --exact` (repaired=False)

## Task
Verify which Fernbank roads, topography, tunnels, RockForge and wingsuit parts are live and which are still separate or preliminary.

## Context
Generated Sandbox stock project under /tmp/fernbank-replacement-check.LA935X/stock, built at 5694f0cb31256e047fdee9284110a54d139043e4. Local native road studies were consulted for comparison.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** The stock project's terrain and road source determine the difference between loaded Oxide survival and separate Timber Camp road geometry.
**Action:**
```
rg -n 'RoadKind::Dirt|fn build_roads|fn build_tunnel_features' crates/foreplay-showcase/src/layout.rs; read docs/design/foreplay-road-corridors.md and crates/foreplay-player/src/oxide_mst_view/mrsdaisy_road.rs
```
**Observation:**
```
Stock Sandbox has a deterministic 1 m height grid, fixed road layout, and Causeway asphalt, lane and bridge support. Dirt paths and ford use island terrain. Timber Camp's logging profile and the divided highway fixture have separate consumers.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Confirmed the glass-tunnel scene and boundary behavior through the stock renderer and collision test.
**Action:**
```
fernbank-release-check --still --capture /tmp/fernbank-level-review.C0WvA6/level --views 09_tunnel_inside,09b_tunnel_junction,11_switchbacks --width 1280 --height 720 --ss 1.25; ./target/debug/deps/foreplay_showcase-815954fd74f189bb play::world::tests::glass_tunnel_is_dry_inside_and_solid_outside --exact
```
**Observation:**
```
Three stills recorded the curved tunnel, observation junction, and coastal switchbacks. The dry interior and solid exterior test passed. Launch logged 1695 RockForge boulders and 14916 Causeway support triangles. The separate cliffs, cascade geometry and CaveForge passages were outside that provider coverage.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** The banked flight and parachute sequence distinguishes flight implementation from the visual garment.
**Action:**
```
fernbank-release-check --spawn skydive --play-script /tmp/fernbank-level-review.C0WvA6/flight.json --capture /tmp/fernbank-level-review.C0WvA6/flight --width 1280 --height 720; fernbank-release-check --spawn skydive --play-script /tmp/fernbank-level-review.C0WvA6/suit-side.json --capture /tmp/fernbank-level-review.C0WvA6/side --width 1280 --height 720
```
**Observation:**
```
Six captures confirmed FREEFALL, WINGSUIT up to 82 km/h in the test, and PARACHUTE. An oblique view showed panels with patchy shading and a prominent vapor wake. The source generates membranes from posed joints and a separate canopy, while a production wearable suit remains open.
```

## Verifier Notes
One passing collision test and inspected native level and flight captures. Source inspection and existing runtime receipts covered the road, terrain and boulder provider identities. The suit appearance remains a visual gap.
