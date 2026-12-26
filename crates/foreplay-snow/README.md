# foreplay-snow

Snow you can dig, pack, throw and build with. One mass ledger covers the ground,
flowing snow, broken pieces, grains, snowballs and built walls.

```sh
cargo run --release -p foreplay-snow --features app --bin snowfield
```

| Key | Does |
| --- | --- |
| WASD, Shift, Space, Q | walk, run, jump, crouch |
| Right mouse or R | dig a handful; keep holding for a bigger ball |
| F | pack the ball harder |
| Left mouse or E | hold to wind up, let go to throw |
| N / G | set the ball down as part of a wall / smooth the wall |
| B | start rolling a big ball from the snow ahead; walk to roll it bigger; B again leaves it, on top of the ball you look at if it is small enough (a snowman) |
| V | take the shovel out or put it away; left mouse cuts a load, left again heaves it, right mouse lays it as a block |
| I | start an igloo in front of you (or go on with it); left mouse sends the block in hand to where its outline shows; I again puts it aside |
| C | climb into the snowcat (or out); W/S drive, A/D steer, Q raises the blade, which ploughs the snow ahead into a heap and breaks walls |
| P | start a snowball fight against Juniper, Otis and Wren, or end it. They scoop real snow, hide behind the walls, aim and throw; each hit cools you, and at zero warmth you are down for three seconds. First to 8 knock-downs wins; the score is in the window title |
| H | play the showcase, or stop it: eight scenes (wading, gloves, impact, shovel, snowman, plough, igloo, fight), each a script pressing the same keys on the live snow with its own cameras. Space skips to the next scene; the title shows the scene and its caption |
| - and = | one degree colder or warmer. Above freezing the snow melts, packs wet and turns to slush in the hollows; back below freezing it gets a crust that carries a soft step |
| M | sound on or off |
| T, 1 2 3 | slow motion, evening / noon / blue light |
| Esc | let go of the mouse |

The window title shows frames a second, the slowest recent frame and the time the
snow takes. More options:

```sh
snowfield --bench                # times a fixed scene: snow, hand-over, finished picture
snowfield --shots out            # saves pictures of the same scene
snowfield --size 1280x720        # in real pixels; also sizes the window
snowfield --browser              # as coarse as the browser version, to compare
snowfield --shots out --sound out.wav   # what the fixed scene sounds like
snowfield --shots out --watch 2.3,40   # pictures from 2.3 m away, 40° round from the front
snowfield --fight hard           # start in a snowball fight (easy, normal or hard)
snowfield --show 1               # start the showcase at scene 1; with --shots, pictures of each beat
```

The walker is a real human shape under the parka when `scripts/snow/fetch_body.sh` has fetched
Meta's MHR mean body (Apache-2.0, pinned sha256) into `assets/snow/body.grig`. That file is never
committed; without it the walker keeps its drawn figure. `FOREPLAY_SNOW_BODY` points elsewhere.

## Layers

| Feature | Adds | Needs |
| --- | --- | --- |
| none | `Field`, `Bubble` (MLS-MPM), `Debris`, `World` (built snow), `Snow` over all of them | `libm` |
| `parallel` (default) | all cores; the result does not depend on their number | rayon |
| `render` | `Renderer`: snow, needles, ice, powder, light, finishing | wgpu |
| `play` | gloves, balls, a walker on `foreplay-gameplay::Avatar`, the forest clearing | foreplay-gameplay |
| `app` | the `snowfield` window | winit |

Without features nothing here knows about an engine or a graphics card, so another
loose material, such as wet sand, can use `mpm`, `field` and `debris` as they are.

## Detail

`Detail::BROWSER` computes what the browser version computes, bit for bit.
`Detail::FINE`, the default, is finer everywhere and never chunkier:

| | Browser | Fine |
| --- | --- | --- |
| Ground cells | 2 cm | 1 cm |
| Spacing of flowing snow | 1 | 0.7 |
| Grains for the same snow, and their mean radius | 1, 2.7 mm | 5, 1.6 mm |
| Largest piece of a burst at -3 C, mean of 300 | 31.8 mm | 19.8 mm |
| Half of all pieces are below | 10.9 mm | 6.2 mm |

## How it breaks

One blow gives big pieces, crumbs and powder at once, by `foreplay_lattice::shatter`, in the fine
setting. Cold loose snow goes to powder with a few clumps, packed cold snow to blocks with flat faces
that keep the thickness of their slab and tip over to lie flat, thawing snow to rounded clumps. Pieces from 8 mm in radius grip,
roll and lie on each other (`foreplay_lattice::pile`), the 1,200 biggest at once; crumbs only lie on
the snow. [Before and after](../../docs/design/foreplay-snow-evidence/breaking.jpg), drawn by
`cargo run --release -p foreplay-snow --features app --example break -- out 34,150`.

- Measured, with sources in `shatter.rs`: the law of the sizes, the strength of snow by its density
  and water, and in `field.rs` the slope at which its grains rest.
- Our own choice: that a real lump breaks at 0.6 of the speed that strength asks for, how hard fresh
  faces stick, and from which density and temperature pieces are blocks instead of clumps.

## Checked

- `tests/browser_match.rs`: walking, digging, packing, throwing and settling against
  numbers recorded from the page's own WebAssembly (`browser_match.mjs` records them).
- Unit tests: mass books, angle of repose, stability, one core against four, piece
  sizes, hands digging, packing, throwing and setting down.
- Every shader translates to Apple's shading language.
- [Pictures beside the browser version](../../docs/design/foreplay-snow-evidence/browser-vs-native.jpg),
  from a software renderer.

Snow per frame over the 691 frames of the fixed scene, four cloud cores, December 22,
2026, middle of four runs taken in turn:

| | Median | 99th percentile | Slowest |
| --- | --- | --- | --- |
| Browser version in Node | 1.9 ms | 7.5 ms | 15 ms |
| Native, same detail | 1.5 ms | 6.7 ms | 7.5 ms |
| Native, fine | 5.2 ms | 14.8 ms | 21 ms |

Two changes then cut the slow frames. A clump of flowing snow (the ball in the glove, a
fresh scoop) sat in so few columns that spreading it over cores left most of them idle;
now eight fixed runs of particles each fill their own copy of the clump's grid box and the
copies are summed in run order, so the answer still does not depend on the number of
cores. And a whole burst of pieces that fell asleep together used to sink into the ground
in one frame; now at most 400 sink per frame (`Detail::settle`, unlimited in the browser
setting). Snow alone over the same scene, same four cores, one run each, without drawing:

| | Median | 99th percentile | Slowest |
| --- | --- | --- | --- |
| Native, fine, before | 4.5 ms | 12-17 ms | 15-21 ms |
| Native, fine, after | 3.6 ms | 7.5 ms | 8.7 ms |

**Not measured:** any real graphics card, any Mac, and so the frame rate. Run
`--bench` there before calling it fast.

## Not here

Everything on the browser page is here now. Two differences in the showcase: the native walker's
arms follow the roller, shovel and igloo blocks as a player's do rather than the browser's hand-placed
poses, and the bough throw and the lantern inside the igloo are left out.

No other Foreplay scene uses this crate yet; one that does must hand over its
depth to `Field` rather than keep a second pack beside it.
