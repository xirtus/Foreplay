# Coastal Temple Island

The Z-4 headless route begins on a wooden landing, crosses a basalt courtyard between rows of torches, turns at a bell wall, then circles back. The first 12 seconds cover the landing and the first turn.

```sh
cargo run --offline --locked -p foreplay-player -- --run-fscn-headless templates/coastal-temple-island/coastal_temple_island.fscn 1440
cargo test --offline --locked -p foreplay-player --lib coastal_temple -- --nocapture
```

The `hero` node supplies world-space waypoints in `temple_route` and a speed in metres per second. Movement follows the XZ plane. A forward ray checks for obstructions and a downward ray follows static boxes within 0.4 m of the current elevation. The spring camera follows the hero. The scene also drives the wave field, sky clock and fog model.

Each 120 Hz tick samples the visible contribution of 16 flickering point lights at the hero. Footfalls excite a modal resonator every 0.85 m. Timber uses HollowWood and the stone proxy uses WetConcrete. The latest 400 mono samples at 48 kHz are available in `HydratedGameSession::temple_walk`. The headless runner does not play audio.

## Z-4 measurement boundary

This CPU scene uses boxes for the pine trunks, terraces and pillars. Its light probe evaluates visibility at one point. Use it to test simulation and replay.

For the interactive island, follow the [GPU benchmark and browser export instructions](../../docs/ports/temple-gpu/README.md). The separate six-bank shader stages 32 KiB per workgroup and generates a full frame using 256 lanes per tile. The optional split profile uses 16 KiB per dispatch plus a 48-byte-per-pixel intermediate. The HTML player supports camera orbit, navigation, sound and timeline scrubbing. The GPU measurements include readback and the reference uses the same procedural scene.

The [graduation criteria](../../docs/ports/04_console_magic_and_symbolic_math_moonshots.md#measured-progress) remain stricter than the local benchmark. See the reports before choosing a production renderer.
