# Generated surface history

The native player bakes surface finish when cooking saved RockForge meshes
and Hornbeam bark. Both player draw paths share these meshes. The optional
node properties below accept numbers from zero to one. Missing or non-finite
values become zero. These properties describe extra exposure since generation.

| Property | Effect |
| --- | --- |
| `surface_wetness` | Current film darkens and smooths the surface |
| `surface_stain` | Deposited material collects more strongly in recesses |
| `surface_scorch` | Retained char darkens and roughens the finish |
| `surface_polish` | Repeated rubbing smooths exposed faces and softens relief |

[SurfaceHistory](../../crates/foreplay-render/src/weather_surface/history.rs)
can also take successive field observations. Pass the wetness and scorch in
`DeformableSurfaceField::sample_coupling(...).wear_latents` to `record`, plus
the suspended dirt fraction and incremental rubbed fraction. Falling film
leaves dirt behind. Sample with `finish` from the original material every
time. The player reads saved properties at rock load and checks for edits
on cached trees. Use
`runtime::surface_history` and `runtime::write_surface_history` with an
existing node. The writer rejects unrelated nodes and nonnumeric property
collisions before changing any channel.

The player tracks the first confirmed controller contact on a generated
stone. Consecutive contacts on that stone accumulate polish with measured
tangential travel. The response uses a tuned 50 m travel scale. Pauses,
jumps between colliders, teleports and stationary contacts add no wear.
The live draw updates its single roughness value. Loading the saved scene
also restores local relief smoothing and crevice weighting. This is
object-wide polish. Write the active scene through the normal save path to
retain it on disk. The host still supplies any live weather observations.

Residue has 72 cm patches, 9.5 cm streaks and 9 mm flecks in the source
object's coordinates. Each band fades as the longest incident mesh edge
approaches half its wavelength. Fine detail therefore disappears on coarse
meshes. RockForge already supplies mineral, pore, mottle and stain channels.
`RockMaterial::sample_filtered` filters those separately, retaining the full
sample for tile baking. The vertex fallback uses the tangent component of
relief slope and bakes part of the crevice occlusion into linear color.
Hornbeam uses maturity, aridity and flexibility to accumulate more residue
near the root. Leaves retain their original coloring. These draw items
have a single roughness per mesh, so the player averages roughness.

At scene load, shadow-casting standalone rock vertices supply a sparse
24 cm near-field occlusion bake on the world-space road and terrain meshes.
One point per occupied cell and 27 neighboring lookups bound sampling work.
The bake skips scenes over 131,072 occupied cells. Distant or sparse meshes
can miss contacts. The effect is a static ambient approximation, independent
of direct sun shadows. It changes only receiver RGB. Rapier positions,
triangle winding, indices, and collision policy stay unchanged.

Run the focused checks from the engine root.

```sh
cargo test --locked --offline -p foreplay-render --lib weather_surface::history
cargo test --locked --offline -p foreplay-render --lib rock_material_bakes
cargo test --locked --offline -p foreplay-player --lib runtime::rock_scene
cargo test --locked --offline -p foreplay-player --lib runtime::flora_scene
```

## Fernbank indirect light

[Player optics](../../crates/foreplay-player/src/hyper_light.rs) selects a
directional diffuse bounce for Fernbank through the last component of
`Optics.adjust`. Keep Post enabled. [The composite
shader](../../crates/foreplay-player/src/hyper_shade.wgsl) reuses the eight
ambient occlusion samples and the camera-relative inverse transform. A
contributing surface must face the receiver. Its visible normal comes from
two neighboring depth samples. Sky irradiance depends on the emitter normal.
Direct irradiance uses sun direction and, when enabled, one filtered shadow
comparison at the emitter. No additional frame targets or readbacks are
required in the player. Track H retains its original lighting.

The segment visibility test checks projected depth halfway to the source
and at one quarter for spans over eight pixels. A thin divider can fall
between those samples. Sharp depth discontinuities and the viewport edge
reduce confidence. This is one screen-space bounce. Surfaces outside the
view and hidden layers cannot contribute. Local lamps keep their own direct
pass. Static terrain contact and SH9 lightmap rendering retain their existing
paths.

Run the [hardware fixture](../../crates/foreplay-player/src/fernbank_bounce_gpu.rs)
on a machine with a graphics adapter.

```sh
cargo test --locked --offline -p foreplay-player --bin foreplay-player fernbank_bounce_gpu -- --ignored --nocapture
```

The fixture renders a neutral floor by an inclined red surface and samples
384 receiver pixels. It exercises both the isolated indirect term and the
player fragment entry point. In an Apple M5 Metal run, the divider reduced
the summed red diagnostic from 25,244 to 2,882. Turning the emitting side
away reduced the previous 95,554 to zero. Shadowed, unlit and excluded
sources each returned zero with no sky fill. These diagnostic values use
24× amplification and 8-bit channel quantization. They are useful for
relative comparisons within the fixture. The complete composite showed
a smaller red reduction from 35,570 to 34,496 because direct light remained.
