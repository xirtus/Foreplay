# Snow, weather and persistent contacts

There is no single universal snow system in this checkout. Choose the existing
owner already present in the scene. One real, public primitive is the
mass-conserving `SnowpackField` weather/carve model:

```rust
use bevy_math::Vec2;
use foreplay_physics::xtricky_snow::SnowpackField;

let mut snow = SnowpackField::new(64, 64, 0.5, 0.12);
snow.step_weather(1.0 / 30.0, 0.0002, Vec2::new(0.4, 0.8), -3.0);
let s = snow.sample_snow(0.0, 0.0);
println!("depth {:.3} m, compaction {:.2}", s.snow_depth_m, s.compaction);
```

Read [xtricky_snow.rs](../../crates/foreplay-physics/src/xtricky_snow.rs). It
has weather accumulation, wind redistribution, melt/refreeze, mass-conserving
`carve_trench`, response evaluation and `WorldField` sync. It is a layer, not
a licence to replace the pack in an existing scene.

## Which owner?

- **Rainline seasonal play:** use its authored seasonal pack, contact-trail
  tiles, Neptune ice/drainage and save path. Start at
  [the Rainline guide](../../crates/foreplay-player/src/bin/rainline/README.md)
  and see [Rainline seasons](../design/rainline-seasons.md). Do not drop a
  second `SnowpackField` beside it.
- **A generic game needing an evolving snow layer:** start from
  `SnowpackField`, sync changed cells to `WorldField` with
  `sync_to_world_field`/`update_world_field_region`, and use the field's
  `ResponseCard` for grip. Remember `sync_to_world_field` overwrites target
  cells in its region; scope it to owned snow cells.
- **Weather visuals/atmosphere:** `foreplay-render::weather_surface` and the
  atmosphere/weather modules. They consume a weather state; they must not be
  the gameplay snowfall or wetness authority.
- **Footprints/trails/mud:** `foreplay-terrain::contact_trail` and the Rainline
  reference implement stateful, saved contacts.

## Rules

- Decide in writing which system owns snow depth, temperature, liquid water,
  compaction and ruts. Keep one owner for each. A render normal-map snow layer
  is never the gameplay depth.
- Weather is a forcing input to the owner. Do not have snow, water, Flora and
  the HUD each sample a different random rain value. Use one seeded snapshot.
- Step the owner at its declared rate; cache/visualise the result afterwards.
  Persist only game-relevant state, with bounded sizes and declared tolerances.
- Moving snow between snow/water/air is a mass ledger. Check what was offered,
  what the receiver accepted and what remains. Do not delete rejected meltwater.
- Re-verify shoreline/contact revisions after an edit. A cold reopen is part of
  a snow persistence claim.

## Verify

```sh
cargo test --locked -p foreplay-physics --lib xtricky_snow
cargo run --locked -p foreplay-player --bin rainline -- --verify-snow-drive
```

Add a deterministic weather sequence with one warm and one cold step, check
mass before/after, and compare a save/reopen. For a new scene, do not claim a
trail survives restart until the actual player journal reload has exercised it.
