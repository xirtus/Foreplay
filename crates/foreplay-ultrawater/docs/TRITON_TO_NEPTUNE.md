# Triton → Neptune porting guide

**Triton** is the Rust rewrite of Gelatin's Ultra Water island (`crates/foreplay-ultrawater`, MIT).
It is a faithful port, checked against upstream with node parity fixtures and against the live
demo at gelatin.dev. **Neptune** (`xirtus/neptune`, MPL-2.0, re-exported by `foreplay-render`) is
the water every Foreplay game uses. The plan: Neptune takes the pieces below that Triton does
better. Triton stays as the reference bench to measure against.

Licences: Triton code is MIT (© 2026 Humpalumps / Ian Cadle for the upstream parts), so it can go
into MPL Neptune. Keep the credit comments and `THIRD_PARTY_NOTICES.md` entries for anything you copy.

## Run Triton

```sh
# once: bake the live photo materials (gitignored, 32 MB)
ULTRA_WATER_SRC=/path/to/gelatin-ultra-water-native node crates/foreplay-ultrawater/tools/live/materials.mjs
# window (WASD fly, N/P views, J ride the jet ski: W/S throttle, A/D steer)
cargo run --release -p foreplay-ultrawater --bin ultra_water
# headless captures of the 15 release views
cargo run --release -p foreplay-ultrawater --bin ultra_water -- --capture OUT \
  --views "Beach walk,Breakers,Pier dive,Surf run,Open ocean,Golden hour" [--quality ultra] [--build live|src]
```
`cargo test -p foreplay-ultrawater` runs on any Vulkan device (lavapipe works headless).

## What to port into Neptune (in priority order)

| # | Feature | Triton files | Why it beats Neptune today |
|---|---|---|---|
| 1 | Shore map + swash + coastal foam memory | `src/water/shore_map.rs`, `coastal_memory.rs`, `rock_field.rs`, shaders `water_shore*.wgsl` | Waves feel the depth: shoaling, travel time to the beach, run-up and backwash, foam that lingers where waves broke. |
| 2 | Plunging-breaker curl sheets | `src/water/ocean_surface.rs` (`Curl`, `BreakerSheet`, `cs_curl`, `vs_curl`/`fs_curl`), `shaders/live/ocean_surface.wgsl` | Real curling lips on the surf line, solved per station on the GPU. Only active with `Build::Live`. |
| 3 | Lip spray + jet ski wake | `src/water/spray.rs` (`Spray::with_live`, sheet spray), `water_shared.rs` (`JetWake`, `update_hull`) | Spray thrown off each breaking lip; wake with a hull-fit water plane and a pressure boost on the closing face. |
| 4 | Wind-calibrated whitecaps | `src/ultra/whitecaps.rs` | An async readback of the foam memory every 30 frames sets the foam threshold so coverage matches Monahan & O'Muircheartaigh (1980): 0.69 % at 9 m/s, against about 0.1 % upstream. Cheap and physically grounded. |
| 5 | River current field, river surface, falls | `src/water/river_field.rs`, `river_surface.rs`, `falls.rs` | Baked flow field drives the river surface; the falls use 3 sheets, 15 spouts, spray and mist. Compare with Neptune's fluid-sim falls and keep the better one. |
| 6 | Dense ocean grid + SSAA | `src/ultra/mod.rs`, `supersample.rs`, `ocean_surface.rs::with_photo_angular` | 768 angular steps (upstream uses 384) turn short crests into real geometry. 2x2 SSAA cleans up sun glitter and foam lace. |
| 7 | Water query (GPU height readback) | `src/water/water_query.rs` | Non-blocking readback ring that floaters and gameplay use to get water height. |

Neptune already has an FFT ocean with JONSWAP/TMA, LEAN, foam and caustics, so for the open-sea waves themselves,
render the same views in both and keep the better one. Triton's ocean (`ocean_sim.rs`) measures
3.27 / 0.38 / 0.053 m height std per cascade, against 3.29 / 0.40 / 0.053 m in the live demo.

## How to port each piece

1. Read the Triton module and its test (`tests/<name>.rs`). Each Rust function names the upstream JS it ports.
2. Port into Neptune's frame (bind groups, uniforms). Keep Neptune's `// @@NEPTUNE_RT_BEGIN/END`
   hooks and bind group 1 in `ocean_render.rs` intact (the ray-traced shadows and reflections).
3. Render the same views in Neptune and in Triton at the same camera, and put them side by side.
   Reference frames of the live demo are in the project files at `ultra-water/oracle/`. Only beach-walk, breakers, lagoon and
   underwater are 1:1; the other 11 were captured horizontally stretched.
4. Keep a feature only if the side by side shows it looks more real. Note the cost per frame.
5. Post results on Foreplay issue #3 (water) and #6 (engine hub).

## Going the other way (Neptune → Triton, Claude's side)

Planned for Triton's Ultra tier: Neptune's ray-query water shadows/reflections (`ocean_rt.rs`)
and its real-time fluid-sim falls. Results will be posted on issue #3.

## Still missing in Triton vs the live demo

The sea cave and its view, the live river bend and valley ground (`mountGorge`), and a real-window test of the jet ski on the Mac.
