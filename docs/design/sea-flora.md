# Flora under water

Crate `foreplay-seaflora` (also `foreplay_flora::sea`). Sea plants grown from a seed, light enough
for any game: it depends on `bevy_math`, `bytemuck` and the interface crate `foreplay-bouquet`.

```rust
use foreplay_seaflora::{SeaLod, SeaPlant, bed, grow, kelp::{self, KelpSpec}};
let tuft = grow(SeaPlant::TurtleGrass, seed, SeaLod::Near);          // vertices, indices
let stands = bed::meadow(seed, [x, z], [40.0, 40.0], 0.125, 0.6);    // where they stand
let kelp = kelp::grow(&KelpSpec { depth_m: 9.0, canopy_heading: 0.4, ..Default::default() }, seed, SeaLod::Near);
```

Giant kelp is made for the depth it stands in: its canopy lies exactly at `depth_m` above its foot,
so measure the water over each rock, and point `canopy_heading` down the current (in the plant's own
space, before its yaw). A handful of plants per depth step of about a metre is enough. `kelp::rope_points` says where a rope
runs, for hands and hiding fish. `Hero` kelp is for one plant right at the camera.

## Changing them

Every plant has its own sliders (`knobs(plant)`: key, label, hint, unit, ends, usual value, and which
to show first). A `Style` holds where they stand:

```rust
let mut style = Style::new(SeaPlant::Oarweed);
style.set(Dial::Stalk, 130.0);            // centimetres; clamped to its ends
style.set(Dial::Softness, 1.6);           // 0 stiff, 1 as in nature, 2 limp
style.colour = Some([0.01, 0.06, 0.09]);  // the leaves; stems stay brown
style.material = Some(Skin::Film);        // one of MATERIALS
let plant = style.grow(seed, SeaLod::Near);
let another = style.varied(0.2, 77);      // the same bed, no two plants alike
```

Shape: length, width, fullness, forks, spread, softness, ruffles, age, and per plant stalk height,
straps, gas berries, water depth, canopy. Colour: hue, strength, brightness, light through it. With
all at their usual value a style grows what `grow` gives. A seed stays the same plant while a slider
moves. Nothing is solved again: a stiffer or limper kelp blade turns each step of the settled cloth
towards its base or towards the ground and keeps its length. So a `Near` plant takes 2 ms or less
after the first one, and a slider can be live. Fuller plants cost more triangles, in step with the
slider. `habit(plant)` says where it usually stands: ground, spacing, sizes, slope, tilt and depth.

`kinds()` puts all 13 on the shelf of Bouquet (`foreplay-bouquet`), the tool that paints things on a
map: same sliders, a colour and a material. The tool draws a plain painted mesh; a game takes
`SeaGrown` out of `Grown::native` and draws the plants as below. Giant kelp is grown for the water it
is painted in, sargassum floats.

In the gallery: `sea_gallery OUT oarweed --set softness=0 --colour 0.1,0.02,0.06 --material "Thin film"`.

## Drawing them

1. Upload `SeaVertex` (22 floats: position 3, normal 3, colour 4, look 4, sway 4, hold 4).
2. Vertex shader: paste `SWAY_WGSL`, turn the water into the plant's space by its yaw (and tilt, for
   plants on a wall), call `sea_sway(position, normal, look, sway, hold, water)`.
3. Fragment shader: paste `SKIN_WGSL`, turn the normal towards the eye, call
   `sea_skin(look, color, normal, world_position)`. It returns colour, how much light passes, normal
   and gloss. Hand that to `sea_light` (same file) with the sun, its shadow and the light of the water:
   it is what makes the plants soft and wet instead of leafy. Draw both sides; shadow, fog and
   caustics are the game's.

`SeaWater.velocity` is every push added up: surge, current, a diver's kick, a fish. `acceleration`
makes loose ends lag and may be zero. `lift` is how far the surface is raised; only floating plants
follow it. `sway::moved` is the same sum on the CPU, for a fish that hides in a plant.

Triangles per plant (seed 1):

| | Hero | Near | Middle | Far |
|---|---|---|---|---|
| turtle grass tuft | 1364 | 620 | 120 | 24 |
| manatee grass tuft | 1276 | 580 | 120 | 24 |
| sargassum sprig, 0.4 m | 53226 | 4103 | 1053 | 327 |
| halimeda bush | 7476 | 3738 | 468 | 84 |
| turf patch, 10 cm | 5600 | 1080 | 200 | 20 |
| sea lettuce | 10720 | 2160 | 252 | 30 |
| peacock's tail | 12320 | 1568 | 336 | 80 |
| giant kelp, 12 m deep | 552974 | 37094 | 8056 | 764 |
| oarweed, knee high | 5688 | 796 | 68 | 16 |
| walking kelp, waist high | 14536 | 1188 | 106 | 28 |
| red sheet (Turkish towel) | 17909 | 798 | 147 | 36 |
| sea comb | 30762 | 5058 | 189 | 30 |
| coral weed | 22272 | 2784 | 254 | 16 |

`cargo test -p foreplay-seaflora costs -- --ignored --nocapture` prints it again. Under the kelp
(`cove.rs`), red sheets, sea comb and coral weed sit on the shaded sides of rocks and want tilting to
the rock; oarweed and walking kelp stand upright on the tops. Every level of one
seed is cut from the same grown plant. Coarser levels keep fewer parts, each wider, so that the plant
covers as much of the picture.

## How it works

**Ruffles are grown** (`frill.rs`). A blade is frilled because its rim grows longer than its middle
(Koehl et al. 2008, on bull kelp: ruffles are elastic buckling from faster growth at the edge). The
usual Houdini way is the same idea: Vellum cloth whose rest length grows at the rim. Here a small
position based solver does it when the plant is grown: threads that keep their length, a weak
resistance to folding, a rim that lengthens step by step. A few sheets per species are solved once
and laid along each blade's own curve, so a thousand blades cost no more solving.

**Kelp hangs like cloth** (`drape.rs`). Kelp has no stiff rib, so a blade drawn along a curve looks
like a fern. Here a flat blade is torn into straps, its thick base is held in an arc, and a cloth
solver lets the rest settle in slow water with eddies, a little weight and rims that have grown too
long. That is what Vellum does in Houdini. The settled shapes are kept for every way a strap can
start against the stream, so all straps of a plant trail the same way.
Settling takes about 1 to 1.5 s per kelp the first time it is asked for (four slow cores, release
build), and nothing after that: grow one of each on a loading screen.

**The flesh is soft** (`sea_light`). Light wraps past the edge of the shade and comes out more
coloured, light from behind keeps only the blade's own colour, thicker flesh lets less through, and
a film of slime puts a tight glint on top.

**Motion is a formula, not a simulation** (`sway.wgsl`). Film practice (Pixar's SeaWind for Luca,
Weta's plant clips) keeps ambient motion procedural and simulates only what a hero touches. Drag
grows with the square of the speed until the plant lies flat. Stems bend as arcs that keep their
length; blades on a stem swing round it to trail downstream; loose ends flutter in a wave that runs
to the tip; everything far from the root answers late.

**Close up there are no textures** (`skin.wgsl`). Relief, veins, bands and crust are worked out from
metres along and across the part, and fade out before they get smaller than a pixel.

## Other ways that were weighed

| Way | Verdict |
|---|---|
| Sine waves for ruffles | what the older plants did; reads as a pattern, no two real frills are alike |
| Ruffles from rim growth, solved | **used** |
| Reaction-diffusion or differential line growth for sheets | good for coral lips, needs remeshing; more than sea lettuce needs |
| Hyperbolic surface in closed form | exact for one wavelength, no patches or tears |
| Alpha cards from an atlas | cheap, flat within 3 m, and divers come within 1 m |
| Signed distance fields, ray marched | thin sheets are the worst case |
| Gaussian splats for far beds | worth a try once a real card has measured the meshes |
| Mesh shaders that grow the blade on the card | best for memory; not on all our targets yet |
| Rods simulated per blade on the card | right for the few plants a diver holds; not for 30,000 tufts |
| Baked motion clips per species | large, and does not follow the game's own waves |
| Learned motion | needs a simulator to learn from first |
| Closed-form bending from water speed | **used** |
| Scans | none are ours, and one shape repeats |

## Sources

Study only; no files or numbers of others are in the crate.
SideFX and Houdini lessons: [laminaria under water](https://80.lv/articles/setting-up-underwater-laminaria-in-houdini),
[procedural seaweed](https://matthewburgess.squarespace.com/dev-blog/2019/3/8/procedural-seaweed),
[differential growth with Vellum](https://www.sidefx.com/tutorials/houdini-algorithmic-live-differential-growth-with-vellum/) (its page; the lesson is a video that was not watched).
Films: [vegetation in Luca](https://history.siggraph.org/?p=76815), [Weta's plants](https://www.wetafx.co.nz/assets/Uploads/PDFs/plantsPaper.pdf).
Biology: [kelp ruffles](https://academic.oup.com/icb/article/48/6/834/837623) (abstract),
[giant kelp](https://www.fao.org/3/x5819e/x5819e0a.htm). Shapes and colours were judged by eye on
iNaturalist photos.

## Not known yet

Frame time on a real graphics card. The pictures were drawn by a software renderer.
