# Tryst: one frame for all our graphics

Living design doc: https://claude.ai/artifact/GaHGT5UbqwYAwHcbEUoFsd (this file is the in-repo summary).

Every graphics system used to draw its own small world: its own look-at camera, its own sun,
its own depth convention, its own shadow map. Tryst is the one frame they all meet in. No
project is the base; each brings its best part, and each project's best picture is the bar for
its own part. Fernbank's look is the bar for the whole frame and Fernbank is the first user.
Every step is switchable against the old path and judged on picture and frame time.

## Shared, one of each per frame

1. Frame block (`foreplay-tryst`): camera (reversed depth, previous matrix), time, sun, sky,
   the `foreplay-ground` gust field, weather. Rust `Frame` + WGSL `TrystFrame` (`FRAME_WGSL`).
2. One depth (reversed, Depth32Float) and one HDR target; one Hi-Z for every culler.
3. One light ladder: baked far sun (Matsynth light memory, Rays House StaticSunGrid), one near
   sun map everyone draws into, rays only where they pay (water, Rays House top tier).
4. One geometry path: visibility buffer for big statics, Tessera for everything repeated.
5. One particle path: Iguazu (spray, mist, rain, dust, sparks, snow and sand debris); landed
   particles go back into the GroundMap.
6. One surface program: Matsynth eval over the shared ground cell (wetness, snow/sand, wear).
7. One finish: Fernbank's post (GTAO, underwater, bloom, AgX grade, aerial perspective).
8. One budget: tiers picked from measured milliseconds.

## Steps

1. `foreplay-tryst` + Iguazu reversed depth + Iguazu spray in Fernbank (`FP_TRYST=iguazu`). DONE.
2. Tessera in Fernbank's pass (as Flora does), replacing the CPU instance loop for those.
3. One sun map for Fernbank's casters, Tessera and Iguazu; baked far shadows.
4. One Hi-Z for visbuf, Tessera and Iguazu.
5. Shared ground cell in Fernbank (Rainline wetness, footprints, dug soil, snow and sand).
6. Rays House as the ray traced top tier on the RTX.
7. Fernbank's finish as the shared post for every game and the fpkit template.

## Step 1 results (cloud lavapipe, 1280x720)

The FluidFlux spray needs a standard-depth copy of the scene and, as written, builds a new
particle pool and warms it with 120+ substeps every frame. Iguazu keeps its particles across
frames and tests Fernbank's depth directly.

| View | FluidFlux spray prepare | Iguazu |
|---|---|---|
| 03_falls_hero | 933 ms | 0.1 ms |
| 03d_falls_foot | 343 ms | 0.1 ms |

Picture: the foot boil, side ribbons and crest spray are there; the whitened face of the fall
that FluidFlux's spray volume gives is not yet matched, so the switch stays off by default.
Real-card timing comes from the x17 RTX.
