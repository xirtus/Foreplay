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
2. Tessera in Fernbank's pass (`FP_TRYST=tessera`): the forest floor. DONE. Next: Fernbank's own
   instanced sets (trees, props), to replace the CPU instance loop.
3. One sun map for Fernbank's casters, Tessera and Iguazu; baked far shadows.
4. One Hi-Z for visbuf, Tessera and Iguazu.
5. Shared ground cell in Fernbank (Rainline wetness, footprints, dug soil, snow and sand).
6. Rays House as the ray traced top tier on the RTX.
7. Fernbank's finish as the shared post for every game and the fpkit template.

## Choosing (Fernbank's graphics settings)

`crates/foreplay-showcase/src/settings.rs`. Press P in the game (Esc also shows it when it lets go
of the mouse); arrow keys change a setting and the picture follows at once. The choices are kept in
`foreplay/graphics.json` in the user's settings folder (`FP_SETTINGS` names another file). Captures
and scripts leave that file out, so their pictures are the same everywhere.

| Setting | `--set` | Choices (default first) |
|---|---|---|
| Waterfall | `falls` | `gemini` (Neptune's), `clear`, `threads`, `clumps`, `strands`, `pour` |
| Spray and mist | `spray` | `normal`, `light`, `heavy` |
| Forest floor | `floor` | `simple`, `full` (Tessera) |
| Brighter woods | `bright-woods` | `off`, `on` |
| Corner shading | `corner-shade` | `on`, `off` |
| Fine shadows | `fine-shadows` | `on`, `off` |

A game's `Game.fpproject` can start with others (`launch.graphics`). Gemini's waterfall stays a
choice for good (Andreas, 2026-12-23), also if another becomes the default. `FP_TRYST=iguazu` and
`FP_TRYST=tessera` below still work and mean `falls=clumps` and `floor=full,bright-woods=on`.

## Step 1 results (cloud lavapipe, 1280x720)

`FP_TRYST=iguazu` replaces the whole FluidFlux falls (glass sheets, streaks, spray volume and
the standard-depth copy they need) with:

- `foreplay_tryst::falls`: white sheets along each lip's free-fall path. The pattern is a
  function of where and when the water left the lip, so strands stretch as they speed up; thin
  water tears apart, and foam with round holes spreads over the pool where the falls land.
- Iguazu's drops and mist, kept on the GPU between frames and faded against the scene's depth.

The falls are drawn after the ambient occlusion pass, which reads the rock behind them and
would otherwise draw that rock's creases on top of the spray.

Whole live frame at the falls (`--spawn falls --bench 7`, two runs each, software renderer):
FluidFlux 9.10 and 9.31 s, Tryst 8.90 and 8.39 s. That is a small gain, close to the noise (one
earlier pair of runs had FluidFlux ahead, 6.73 against 8.67 s). The time the CPU is held up in a
frame falls from about 9 s to 0.06 s, because FluidFlux warms a new particle pool with 120+
submits every frame. An earlier version of this file gave 933 ms against 0.1 ms for the spray;
that compared only the FluidFlux set-up call, not Iguazu's own work, and was not a fair
comparison. No real graphics card has been timed yet, so the switch stays off by default until
the x17 has run both.

## Step 2 results (cloud lavapipe, 1280x720)

`FP_TRYST=tessera` draws the forest floor with Tessera in Fernbank's opaque pass: fallen leaves,
moss, sorrel, mushrooms and twigs to 26 m, ferns to 60 m, about 34,000 to 56,000 things in the two
test views, lit by Fernbank's sun, shadows, lamps and fog. Its ferns replace Fernbank's flat ones.
The eye opens up to 3x under trees, where the picture used to be nearly black.

| View (whole still, one run each) | Off | On |
|---|---|---|
| 23_grass_forest_edge | 5.55 s | 6.15 s |
| 23b_forest_floor | 3.63 s | 3.78 s |

So on the software renderer it costs 4 to 11 % more for much more on the ground. No real graphics
card timed yet.

## Falls, second pass

The sheets looked like combed strings: a pattern fixed at the lip is stretched by free fall into
ever longer threads. As in Neptune's falls, the pattern now keeps its length: a finer set of clumps
takes over as the water speeds up. Each clump is a comet with a dense head and a thin tail.
Film any view with `--film FRAMES` (24 a second), for example
`--capture DIR --views 03e_falls_profile --film 48`. Judge falls in motion and close up.
Water that is still whole (at the lip, before air is in it) is clear: it bends the scene behind it,
which the host passes to `FallsRenderer::prepare`. The lip itself heaps and dips over the rock.
Open: the foot is too evenly white up close.

## Step 3, first part: Tessera draws into Fernbank's sun map

The forest floor is a caster in Fernbank's near shadow cascade (a depth-only Tessera view, one mesh
level coarser than the eye sees), so ferns shade each other and the leaves under them. No second
shadow map. Ferns are also darker at the heart and near the ground, where little sky gets in.
Stills on cloud lavapipe with everything on: 6.24 s (forest edge), 4.00 s (forest floor), against
6.15 s and 3.78 s before. Open: Iguazu's grains as casters, and the falls' shade on the pool.

## The rock behind the falls

`crates/foreplay-showcase/src/cascade/wall.rs`. The cliff is cut as one volume on RockForge's grid
(`foreplay-quarry`): buttresses between great joints, each with its own tipped beds; blocks with
broken, leaning faces and struck-off corners; edges worn a second time; cracks with real depth. No
block stands out further than the free fall of the water over it. RockForge granite boulders lie on
the brinks, the ledges and in the pool. The same rock stands behind every waterfall setting.

The material (`mat::STONE`, `stone_surface` in scene.wgsl) is the scan's broad tones, RockForge's
grain within 38 m, and Rainline's wet look (`foreplay-wetness`): soaked rock darkens, and a film
runs down it where the falls pass. The first start cuts the rock (14 s on 4 cores) and keeps it in
the cache folder; later starts read it in 0.1 s. `FALLS_DRY=1` leaves the water out to look at it.

Whole stills without water, cloud software renderer, sum of the four falls views, two runs each:
old rock 15.1 and 16.4 s, new rock 16.9 and 18.7 s, about 13 % more. No real graphics card timed.

## The clear waterfall

`falls=clear` is Neptune's clear ribbons with the white taken out, beside `falls=gemini`, which
stays as it was. Neptune turned a sheet white wherever it ran within about a metre of rock, which
on the new cliff is nearly everywhere; `set_whiteness` keeps a fifth of that. The white streaks are
replaced by `FallsLook::drops`: loose drops that show the scene behind them upside down, with a
dark rim, the sky on the edge and the sun as a point, as in `foreplay-raindrops`. They tear off, and
splash up, in bursts of 24. While the picture is open (8.5 ms) a drop draws a short thread, and one
smaller than a pixel is drawn a pixel wide at its own share, so far water glitters without turning
to snow. Look at single drops with `--views 03f_falls_drops`.

## Clear threads: simulate once, play back

`falls=threads` draws clear water that tears by itself. `foreplay_tryst::film` simulates one patch of
a falling sheet at start: particles on a grid (particle-in-cell, Harlow 1964) in a frame that
stretches with free fall. Turbulence gathers the water into threads, holes open between them and
surface tension beads the ends. The patch repeats sideways and in time, about 2 s on one core.

The thickness is kept as 40 layers of 256 x 512 bytes, one per step of time in the air. The shader
looks up the layer for how long the water has been falling and the spot for when and where it left the
lip, so nothing is simulated while playing. Thickness gives the holes, its slope bends the rock behind
and catches the sun, and a longer sample along the fall gives motion blur. A slow billow over each
sheet keeps the sun from lighting a whole ledge at once. Neptune's haze and a few lens drops stay.

The lens drops, here and in `falls=clear`, are now half as bright and leave longer streaks.
Not timed on a real graphics card.

## Step 4, first part: the skyline

`skyline::Skyline` looks out from the eye over the ground heights in 720 directions and keeps how
high the land stands at each distance. A thing whose whole ball lies below that line is hidden. It
errs towards drawing: 1.5 m of margin, the lowest corner of each ground square, and squares over
caves hide nothing. Fernbank uses it for its instanced trees, plants and props with `FP_SKYLINE=1`
(view only; shadows still get everything). In eight views it hid 11 % to 78 % of their triangles for
1.2 to 2.8 ms of one cloud CPU core, and the pictures matched within run-to-run noise. It has not
been timed on a real graphics card, so it is off by default.
