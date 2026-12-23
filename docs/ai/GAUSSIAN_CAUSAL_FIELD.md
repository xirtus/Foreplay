# Gaussian causal field

The durable field is `foreplay_core::causal_field::WorldField`. Work with the
typed cell/card API; do not introduce a parallel `WetnessMap` or `GripGrid`.

```rust
use foreplay_core::causal_field::{
    FieldCellCoord, ResponseCardId, ResponseEnv, ResponsePalette, WorldField,
    WorldFieldCell32,
};

let mut field = WorldField::new(1.0);
let palette = ResponsePalette::curated_default();
let env = ResponseEnv { ambient_temp_c: -3.0, precip_rate: 0.002, ..Default::default() };
let mut snow = WorldFieldCell32::with_card(ResponseCardId::PowderSnow, -3.0);
snow.set_moisture(0.35);
field.set_cell(FieldCellCoord { x: 0, y: 0, z: 0 }, snow);
let response = palette.get(ResponseCardId::PowderSnow.as_u16()).evaluate(&snow, &env);
println!("wetness {:.2}, friction {:.2}", response.wetness, response.friction_mu);
field.step(1.0 / 30.0, &palette, &env);
```

## What makes it different

It is not a visual noise field. One sparse 3D field stores quantized physical
state (32-byte `WorldFieldCell32` cells, 128-byte GPU/CPU
`ResponseCardGpu128` expert cards) and the same field feeds gameplay contact,
rendering, audio, snow/ice, water runoff and deterministic delta replication.
`ResponsePalette` maps categories such as granite, wet basalt, snow, slush,
mud and water to friction, bearing, sinkage, wetness, acoustic, combustion and
ecological responses. Analytical Gaussian kernels and cluster bindings let a
coarse field support dense footprints/splats without making the renderer the
authority. Read the type-level documentation in
[causal_field.rs](../../crates/foreplay-core/src/causal_field.rs) and
[gaussian.rs](../../crates/foreplay-core/src/causal_field/gaussian.rs).

## Use this

- **State:** `WorldField` + `ResponsePalette` + `WorldFieldCell32`.
- **Vehicles/contact:** `foreplay_gameplay::vehicle::Vehicle::step_120hz_causal`
  and `foreplay_gameplay::surface::ContactPatch` / `CausalWorldOverlay`.
- **ECS schedule:** `foreplay-sim::causal_ecs` owns the deterministic active-tier
  schedule (1–30 Hz) and resource/command integration. Do not call a second
  field step from a system that already uses that schedule.
- **Visual projections:** [gaussian_causal_splats.rs](../../crates/foreplay-render/src/gaussian_causal_splats.rs)
  (4D wind/water/spark/explosion splats), MatSynth Gaussian relief, and
  [Neptune/sandbox wiring](../../crates/foreplay-player/src/sandbox_wiring.rs).
  These consume field events/state; they do not decide grip or save state.
- **Explanations and evidence:** [the design report](../design/gaussian-causal-field-overhaul.md)
  and [its review](../design/gaussian-causal-field-report.html). The report
  mixes landed work with open release gates; a proposed coupling there is not
  an installed API.

## Rules

- Pick one owner for each quantity. Water depth comes from Neptune and may be
  copied into the field for contact response; it must not be written back as a
  second water solver. Causeway owns road/support; the field owns material
  response, not road geometry.
- Feed contacts as bounded typed events and commit once after the solve. Never
  update the same cell from render code, a GPU readback and a sim system.
- Deposits conserve mass and return what the receiver cannot store. Use the
  provided receipt APIs; do not assume a deposit succeeded.
- A Gaussian splat is not a query result. Do not read rendered splats for
  gameplay. The authoritative cell/card query is the source of truth.
- Design and verify in metres, seconds and declared units; a visual shader
  gain is not a constitutive coefficient.

## Verify

```sh
cargo test --locked -p foreplay-core --lib causal_field
cargo test --locked -p foreplay-gameplay --lib causal_split_grip_braking_mirrors_contact_and_yaw
```

For a new consumer, test at least a wet/dry pair, a duplicate/late event, a
mid-tick change (must apply next tick), and a replay under different rendering
quality. "The splats look right" is not the gate.
