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

## Precipitation rendering: first slice delivered

The live shared renderer is `foreplay_render::precipitation::PrecipitationPass`.
It is a wgpu 30 pass with two depth-tested instanced draws (snow and rain),
placed after the opaque composite and before transparent water, no depth write
and no gameplay mass authority. Snow uses camera-facing quads, deterministic
per-particle size/habit/terminal speed/flutter and a sixfold folded SDF
(subpixel splat, star/plate, branched dendrite, hero) with a near candidate
shell. Rain uses a 0.5–5 mm sampled size distribution, the Atlas/Gunn–Kinzer
terminal-speed curve, explicit shutter exposure and coverage-preserving
streaks. Rainline maps winter to snow, P to rain (winter sleet is mixed) and
deep snow to snow. The older `foreplay-render::atmosphere` stateless shader is
now a legacy validation path, not the live scene renderer; Fernbank's rain-only
sprite pass and `hyper_shade.wgsl`'s screen-space layers are also not this pass.

```sh
target/debug/rainline --capture-precipitation /tmp/rainline-precipitation
cargo test --locked -p foreplay-render --lib precipitation
python3 scripts/review/snow_precipitation_sizing.py
```

The [rain/snow research report](../design/rain-snow-powder-realism.md) records
the audit, measured sizing probe, 21 gated experiments, and the delivered
first slice. The [native evidence](../design/foreplay-road-tool-evidence/rain-snow-precipitation/receipt.json)
has 1440×900 winter snow, sleet, rain, zero-intensity controls and close
flakes.

The first **shutter-gated near-drop liquid lens** is now implemented as
`foreplay_render::precipitation::PrecipitationLensPass` (preview-only,
`--capture-rain-lens`, default off). It samples `FrameTargets.opaque` and
`sampled_depth`, uses a Gaussian height/normal cap with six taps and a Fresnel
rim, and only opens when projected diameter ≥3 px and shutter smear ≤1.25
diameters. At 1/2000 s the hero 4.03 mm/10.63 px drop bends a leaf/sky edge with
a magenta/cyan fringe (106 changed pixels vs control); at 1/4000 s 68 gated
drops change 672 pixels; at 1/48 s the gate is closed (0 changed pixels). See
[the implementation report](../design/raindrop-lens-implementation.md) and
[native evidence](../design/foreplay-road-tool-evidence/raindrop-lens/README.md).
It is not yet post-water refraction and has no TAA, DOF or GPU-timing proof.

The shared deep-snow walker now calls `Field::body_sweep` over the actual
swept travel: a 0.42 × 0.64 m ellipse removes loose/packed snow down to a
14 cm mattress and redistributes it with normalized side/forward Gaussians
(wide into `rim_m`, tight into `packed_m`). `Field::walk_resistance` builds a
transient `PowderSnow` response card from packing/depth/penetration to slow the
walker; the Field stays the only persistent snow authority. A native capture
moved **43.8207 kg** with **0.8026 m** of cumulative surface lowering,
0.1286 m rim / 0.2353 m packed rise, field residual **−1.64e-5 kg**, and a
0.28 minimum speed scale in 1.032 m loose snow. See
[the walk-plow report](../design/rainline-snow-walk-plow.md). Still open:
angular repose/creep, the regular seasonal-walk path (still boot-stamp only),
mass-bearing near-ground spindrift, compute/indirect clump LOD and GPU timing.

Keep the current scene's seasonal/shared snow field as depth and compaction
owner; rendering a snowflake must never create or remove gameplay snow mass.
The [Niagara/Continuum/Nanite/Tessera audit](../design/niagara-continuum-nanite-tessera-rea-audit.md)
records the live-path evidence behind the current choices: Continuum's unified
world does not advance most of Tier 1 and its Tier 0 GPU path reads back about
7.12 MiB per step; Tessera's frame plan is CPU and Rainline does not call
either; the live `fluid_flux_v2` cluster-cull path is the exception. Do not
describe those libraries as the source of the snow capture until a caller path
reaches a draw or a physics receipt.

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
- **Snow handled by hand (dig, pack, throw, build):**
  [`foreplay-snow`](../../crates/foreplay-snow/README.md). `Snow` owns depth,
  packing, loose pieces, balls and walls under one ledger. Its own window,
  `snowfield`, is the only scene that uses it so far. Do not run it beside a
  second pack over the same ground.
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
cargo test --locked --release -p foreplay-snow --features app
```

Add a deterministic weather sequence with one warm and one cold step, check
mass before/after, and compare a save/reopen. For a new scene, do not claim a
trail survives restart until the actual player journal reload has exercised it.
