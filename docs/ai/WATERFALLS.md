# Waterfalls

Author a river profile first, then let the shared water stack render and
couple the fall. `ProceduralRiverGenerator` exposes plunge-pool anchors that
can be fed to mist/foam and a water receiver:

```rust
use bevy_math::Vec3;
use foreplay_core::pcg_biome_assemblies::{
    ProceduralRiverConfig, ProceduralRiverGenerator, WaterSplineNodeMeta,
};

let river = ProceduralRiverGenerator::uniform(
    vec![
        Vec3::new(0.0, 24.0, 0.0),
        Vec3::new(0.0, 24.0, 8.0),
        Vec3::new(0.0, 3.0, 12.0),
        Vec3::new(0.0, 0.0, 20.0),
    ],
    false,
    WaterSplineNodeMeta::default(),
    ProceduralRiverConfig::default(),
);
for anchor in river.plunge_pool_anchors() {
    println!("plunge at {:?}: {:.1} m drop", anchor.position, anchor.drop_height_m);
}
```

This is the shared river/stream analysis in
[`pcg_biome_assemblies.rs`](../../crates/foreplay-core/src/pcg_biome_assemblies.rs).
It classifies `WaterfallDrop` reaches and emits `PlungePoolAnchor`s; it does
not replace a water simulator.

## Use this

A real waterfall in this codebase has four linked parts:

1. **Terrain/river profile** — authored bed, bank and a steep drop. Use
   `ProceduralRiverGenerator` (or the scene's terrain tools) and keep surface
   triangles, collision and visuals on that same profile.
2. **Water state and sheet** — Neptune `v0.3.0`'s waterfall path plus the
   game's adapter. The native examples are
   [the Oxide inlet adapter](../../crates/foreplay-player/src/oxide_mst_view/waterfall.rs)
   and [the Fernbank waterfall module](../../crates/foreplay-player/src/fernbank_waterfall.rs).
   Read the adapter that owns your map before copying geometry.
3. **Plunge pool and runoff** — a valid receiving water body and downstream
   outlet. The plume, foam, bank wetting and flow ledger must agree with the
   actual crest/discharge; a decorative particle emitter is not coupling.
4. **Contacts and spray** — drive mist/vapour from measured impact points,
   with the receiving pool's depth and velocity. Do not emit from an arbitrary
   point above the cliff.

The older `fluid_flux` and `fernbank_world_props` waterfall scenes are useful
references. They are not a general library API. For a new game, use Neptune's
waterfall path or the adapter already bound to the game's scene; do not add a
fourth rolled curtain shader.

## Common failures

- A waterfall whose visible sheet leaves the water domain or ends above the
  plunge pool.
- Foam/mist growing without any discharge or impact event.
- A second flow simulation driven only by a scroll texture.
- Changing a cliff mesh without recooking the bed, support, mist and water.
- Claiming a waterfall is verified because a screenshot shows white pixels.

## Verify

```sh
cargo test --locked -p foreplay-player --bin foreplay-player oxide_mst_waterfall
cargo test --locked -p foreplay-core pcg_biome_assemblies
```

For a new scene, verify the crest height, first contact, plunge-pool volume,
downstream outlet and a fixed-tick replay after a terrain or water-level edit.
