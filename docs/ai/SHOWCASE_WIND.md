# Showcase spatial wind

`SharedWorldWeather` remains the island's weather state.
[WeatherSystem::wind](../../crates/foreplay-showcase/src/play/weather.rs)
provides the regional XZ vector in m/s, including slow gusts. Use
`wind_at(base, position, t, shelter)` at a world point with simulation
seconds and a blocked fraction from zero to one. Calm stays calm. Two
travelling phases add broad gusts and a smaller crosswind. This is a
visual model with tuned coefficients. It does not resolve building wakes.

* Body cooling and island ambience sample at the avatar and listener.
  Birds sample at their own positions. Near the ground, the forest mask
  shelters them and the attenuation fades to zero by 12 m above ground.
* Rain sheets and nearby train steam sample by the camera. Waterfall mist
  and breaking spray sample at their respective sources. Transient smoke
  and dust share the FX pool's camera sample. The causal solver retains
  small-scale turbulence and the original vertical wind component.
* [Scene WGSL](../../crates/foreplay-showcase/src/shaders/scene.wgsl)
  mirrors the two travelling phases for foliage and worn fabric.
  [Grass](../../crates/foreplay-showcase/src/shaders/grass.wgsl) evaluates
  them per root before the existing wind and trample bend. Cloth ripples
  affect only surface normals. The garment solver owns fit and collision.
  Tryst samples one local vector per view and keeps large-scale drift
  separate so camera motion does not move the whole weather pattern.
* The snowfight host supplies the same sampler to playable snow through
  `foreplay_snow::window::run_with_wind`. The clearing supplies its own
  existing base weather. Airborne powder, accumulated flake drift and the
  listener's wind level use the sampled vector. The optional callback keeps
  the standalone snow crate independent of Showcase. Without it the standalone
  game's original wind, drift speed and sound level are unchanged.

Keep the CPU and shader phases paired when tuning the field. Run the CPU,
shader and snow sound tests with the following commands. The full shader
test cooks the island caves, which can take several minutes in debug mode.

```sh
cargo check --locked --offline -p foreplay-showcase --features snowfield
cargo test --locked --offline -p foreplay-showcase --features snowfield --lib spatial_wind -- --include-ignored
cargo test --locked --offline -p foreplay-snow --features play --lib wind_bed
```
