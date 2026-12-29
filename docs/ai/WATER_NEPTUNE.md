# Neptune water

Gameplay code reads water through the shared `WorldQuery` seam, not through a
renderer-specific GPU struct:

```rust
fn pool_depth(world: &dyn foreplay_gameplay::WorldQuery, x: f32, z: f32, t: f32) -> Option<f32> {
    let water = world.water(x, z, t)?;
    Some((water.height - world.height(x, z)).max(0.0))
}
```

`WaterSample` also carries `normal`, surface `flow` and `breaking`. Behaviour,
audio, VFX and rendering should read the same sample for the same support.
See [the contract](../../crates/foreplay-gameplay/src/lib.rs).

## Use this

**Neptune is the water system for new work.** The workspace uses 0.4.0
at `3fa867bb203f1cdae2bf841da6ea8ba9fe8938e2` for rendering and gameplay,
including the [winter crossing](SPATIAL_INSTINCT.md). The native player pins
`neptune v0.3.0` at `0d57c00959f6259fcd6a71a59f65233d08a516ee` with
`default-features = false, features = ["vapor"]`; see
[the manifest](../../crates/foreplay-player/Cargo.toml) and `Cargo.lock`.
It owns wave/ocean behaviour, shallow-water flow, waterfalls, spray/vapour and
the associated optical passes. Foreplay wires it in the native player:
[Oxide basins](../../crates/foreplay-player/src/oxide_mst_view/water.rs),
[Oxide inlet falls](../../crates/foreplay-player/src/oxide_mst_view/waterfall.rs),
[Rainline water](../../crates/foreplay-player/src/bin/rainline/water.rs) and
[road adapters](../../crates/foreplay-player/src/road_neptune.rs).

The in-tree water modules in `foreplay-render` (`water.rs`, `fluid_flux_gpu.rs`,
`fluid_surface.rs`, `ifft_ocean.rs`, `fluid_flip_gpu.rs`) are substantial, but
they are a separate layer and include experiments and older precision/fallback
paths. **Do not create another shallow-water or ocean state because these
exist.** In GAME mode use the water provider the target game already wires;
work on those modules only in ENGINE R&D with an explicit interface and gate.

## Rules

- Choose one authority for each water body: Neptune's solver for new projects;
  the host's adapter decides which query supplies `WorldQuery::water_at`.
  Never let a render-only ripple texture become the gameplay water level.
- Author the bed and water domain. Waterfalls, rivers, pools and ocean must
  share a sensible boundary; a flat quad with animated UVs is decoration, not
  a waterfall or a water system.
- Buoyancy/swimming use surface height, normal, flow and depth from the same
  sample. A second “wave height” function for AI or hit tests is a bug.
- Do not copy the newer local Neptune checkout, or a pin from a design note,
  into this checkout. It is not the version this Cargo graph resolved.
- Keep the MPL-2.0 boundary: Neptune is a runtime dependency, not a reason to
  add GPL player/editor crates to a runtime library.

## Verify

```sh
cargo tree --locked -p foreplay-player -i neptune
cargo test --locked -p foreplay-player --lib oxide_mst_waterfall
```

For a new game, verify the real query adapter it uses: swim/dive transitions,
shore entry, a shallow-to-deep profile, and one fixed-step replay. Do not claim
water completion from a screenshot alone.
