# foreplay-soil

Forest-floor dirt, the third sibling of `foreplay-snow` and `foreplay-sand`: green and brown,
mossy, layered and moist.

Every column of the `Soil` field holds the layers a soil pit in a damp wood shows, top down:

| Layer | What it is | Dry colour (Munsell) | Dry bulk density |
| --- | --- | --- | --- |
| moss | living feather-moss mat, 1 to 4 cm | 5Y 5/4 olive, greener when wet | 30 kg/m³ |
| litter (Oi) | whole fallen leaves | 7.5YR 5/4, each leaf its own | 60 kg/m³ |
| humus (Oe/Oa) | broken-down organic matter | 10YR 2/1 near black | 220 kg/m³ |
| topsoil (A) | loam darkened by humus | 10YR 4/3 | 1050 kg/m³ |
| subsoil (B) | iron-coated, lighter and warmer | 10YR 5/6 | 1400 kg/m³ |

- `dig` takes them off top down; the walls of a pit or trench show them as bands, because each
  layer's base stays where it was laid down.
- `spill` lays dug soil down as a loose heap that slumps to what its moisture lets it stand at
  (dry crumbs about 33°, damp clods about 40°, saturated soil runs).
- `press` is a foot (heel, arch, ball, tread): moss and litter crush, humus gives a little,
  mineral soil barely; crushed moss squeezes its water into the print and springs back over
  minutes.
- `step` rains on it: each surface soaks and dries by its own `foreplay-wetness` preset (moss
  holds far more than soil), the rest soaks down at the soil's own rate (forest humus takes
  100 mm/h, a trodden path or a print much less, the clay subsoil at the bottom of a pit a few
  mm/h) and what still lies on top runs to lower neighbours and pools.
- `mass` and `water` read the books back from the cells.

`SOIL_LOOK_WGSL` is the matching look: `soil_relief` (micro height: moss hummocks and cushions,
leaves lying over each other, clods and crumbs) and `soil_look` (colour, roughness, normal,
cavity, moss translucency and sheen) for a `SoilMix` of layers. It gives the dry surface; wet it
with `foreplay-wetness`'s `wet_look.wgsl`. `soil_forest_floor(p, n, pixel_m, wet_chart)` needs
no field, for terrain meshes that only know a world position and a normal.

```sh
cargo test --release -p foreplay-soil
cargo run --release -p foreplay-soil --features render --bin soilpatch -- --shots out --size 1920x1080 --samples 2
```

`soilpatch` ray-marches a 6 m patch at 1 cm (relief baked at 2.5 mm) and draws: the floor dry,
moss and leaves close up, a 45 cm trench and its heap, footprints in the moss, and the same
after 35 minutes of 25 mm/h rain. About 8 s a picture at 1080p on lavapipe.

Not yet: the shared `foreplay-lattice` `Ground` trait (so the Roller and Shovel work on dirt),
mud (saturated soil that flows), roots, fungi and twigs, and Rainline's ground using the look.

## The floor as real pieces

`Shapes::grow(seed)` grows about 80 meshes (moss tufts of three kinds shoot by shoot, beech, oak,
birch and maple leaves, clods, stones, twigs, roots, wood sorrel), each with lighter versions for
farther away. `scatter(&soil, &shapes, window, seed)` lays them on a `Soil`: each piece rests on
what is already there and raises it for the next, big clods roll to the foot of a heap, roots
stick out of cut walls. The result is plain data (`Mesh`, 36-byte vertices; `Piece`, 64-byte
instances), the layout `foreplay-tessera-scatter` draws.

`PieceRenderer` (feature `render`) draws still pictures with a soft sun and sky light gathered
from many directions. It is for judging the look, not for games: 1 to 5 minutes a picture on a
software driver, not measured on a real card.

```
cargo run --release -p foreplay-soil --features render --bin forestfloor -- --shots DIR
```

`--only 1-knee` (or 2-close, 3-cut, 4-heap, 5-clods, 6-wall, 7-mulch) draws one; `--size 1280x720
--samples 1 --sky 10` is quick.

## Leaf mulch

`Mulch::lay` builds a pack of single leaves, crisp on top, pressed and rotten below. `pull` takes
a handful: dry litter comes off leaf by leaf, wet litter in mats, rotten leaves tear and crumble.
`cut` slices the bed open. Mass is booked leaf by leaf. The stickiness and tear strengths are
plausible settings, not measurements. The lifted mat is posed, not simulated.

## Live

`live::LiveFloor` draws the same pieces frame by frame on your own device, through
`foreplay-tessera-scatter`: `LiveFloor::new(&dev, &floor, &shapes)`, then
`draw(&dev, &queue, &shot)` gives a toned RGBA8 texture. `set_pieces` swaps the pieces after
something was pulled apart; the ground mesh stays. The sun's shadow map is redrawn when something
moves, one of 16 sky directions is renewed each frame, and frames are blended.

Better, tell it what lies still: `set_floor(&dev, &pieces, around)` and `set_loose(&dev, &pieces)`.
The floor then remembers its own sky light (`light_memory.wgsl`): two maps from straight above,
baked into 48 bytes a cell of 5 mm, and only near `around` when a small spot changed. The sky maps
draw the loose pieces alone. Put in `loose` whatever hangs over something else, such as a held
handful or the side of a pile: a map from above cannot see under it. `forestlive --sky-maps` draws
the older way, to compare.

    cargo run --release -p foreplay-soil --features app --bin forestlive

The title bar and `target/forest-times.txt` say how many milliseconds the graphics card spent on
each step of a frame. The same without a window: `--features render --bin forestlive -- --frames 120
--size 1920x1080`.

`forestshow` films the floor frame by frame (moss, a spade digging, the cut wall, bare hands pulling
mulch apart), however long a frame takes, and goes on where it stopped:

    cargo run --release -p foreplay-soil --features show --bin forestshow -- --dir OUT

The dig, the heap and which leaves come away are the crate's; how the spade, the hands and the
falling pieces move is scripted in the film.

opens a window: click to look, W A S D to walk, Q and E lower and higher, hold the left button to
lift a handful of mulch, Space moves the sun. `--frames N --shots DIR` runs without a window and
prints times. Speed on a real graphics card is not measured yet.

## Throwing soil

With the `iguazu` feature, `throw::Throw` turns a dug `Spoil` into particles on the graphics card.
Each crumb is one horizon's soil and knows its kilograms. Where it comes to rest its mass goes back
into the field with `spill`, so the heap grows out of the crumbs that made it.

```rust
let mut throw = Throw::new(&dev, &queue, &soil, 1 << 16)?;
let spoil = soil.dig(x, z, 0.12, 0.08);
throw.particles.set_height_field(&dev, &queue, &ground(&soil))?;
throw.fling(&queue, &mut soil, &spoil, Toss { from, velocity, spread: 0.08, crumbs: 5000 });
// every frame
throw.step(&queue, &mut encoder, dt);
throw.collect(&dev, &mut encoder);
// after submitting
throw.settle(&dev, &queue, &mut soil)?;
```

`soil.mass()` + `throw.in_flight()` + `throw.outside()` always adds up. Nothing waits
for the graphics card: what lands in one frame is ground a frame or two later.
`soilthrow` draws it: `cargo run --release -p foreplay-soil --features render,iguazu --bin soilthrow -- --shots DIR`.
