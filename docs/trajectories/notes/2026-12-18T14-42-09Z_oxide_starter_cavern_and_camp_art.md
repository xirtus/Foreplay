# 2026-12-18T14-42-09Z_oxide_starter_cavern_and_camp_art

- **Timestamp:** `2026-12-18T14:42:09Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `rust-game-engine-asset-swap`
- **Verifier:** `PASS` via `rustc --edition=2024 --test /tmp/oxide-world-art-check.rs -L dependency=target/debug/deps --extern bevy_math=target/debug/deps/libbevy_math-8ade66c7a09930c9.rlib --extern serde=target/debug/deps/libserde-ab1fc51913e68a6e.rlib -o /tmp/oxide-world-art-check && /tmp/oxide-world-art-check --nocapture` (repaired=False)

## Task
Improve the Oxide multiplayer Starter Cavern and Timber Camp's rock, sand, trees and groundcover. Document the supplied visual references and reusable Fernbank wildlife.

## Context
fp-engine, foreplay-player, oxide_mst_view. The mounted multiplayer slot remains the collision and placement source.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** The mounted world coordinates and existing Oxide captures identify the playable cave, camp, and shoreline camera anchors.
**Action:**
```
Read the mounted world.json mst_pro_island placements and inspect Starter Cavern, Timber Camp and two-client giant baseline screenshots.
```
**Observation:**
```
Starter Cavern and Timber Camp share mst_pro_island. The prior cave shell measured 41.35 × 11.45 × 45.23 m. The mounted tree list contains three distinct mature pine families. The giant clearing is separate.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Rendering substitutions can add local relief while keeping the multiplayer placement, collision, and activity coordinates.
**Action:**
```
Edit rock.rs, scene_art.rs, shoreline.rs, groundcover.rs and woodland.rs. Replace the cave floor material, subdivide large ledges, vary mature tree silhouettes and filter plants by habitat and authored activity placements.
```
**Observation:**
```
Rock uses independently staged floor and wall sections. Sandstone and sand are matte. The existing camp scatter remains one render-only mesh; generated foliage stays outside the authored activity clearances.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Use only locally verified provenance and bind wildlife to its appropriate terrain and simulation role.
**Action:**
```
Read Fernbank's asset register, rea_living_ecosystems.rs, hyper_draw.rs, fernbank_world_props.rs and the Oxide deer binding. Write oxide-mst-environment-art.md and update assets.md.
```
**Observation:**
```
Fernbank has a gull flock, an articulated gull pass and an ocean school. Oxide's authoritative deer still mounts SKM_red_deer source rigs. The reviewed Fernbank mount and SupraSurfer inventory contain cooked marine species but no observed independent deer donor.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Verify the actual rock and shore modules in a standalone harness while the full scene builds separately.
**Action:**
```
rustc --edition=2024 --test /tmp/oxide-world-art-check.rs -L dependency=target/debug/deps --extern bevy_math=target/debug/deps/libbevy_math-8ade66c7a09930c9.rlib --extern serde=target/debug/deps/libserde-ab1fc51913e68a6e.rlib -o /tmp/oxide-world-art-check && /tmp/oxide-world-art-check --nocapture
```
**Observation:**
```
12 passed. The replacement measured (40.999886, 11.51598, 44.907925) m, 70,232 positions and 75,652 triangles, including 16,922 floor triangles.
```

## Verifier Notes
Direct standalone mesh, SDF and texture checks. The live Metal renderer and visual comparisons use the shared Oxide test instead.
