# Ombre

Blood, ink, paint and fat mixing in water: how they fall, curl, stretch into skins and thin out, and
how light goes through them. MPL-2.0. Metres, Y up, seconds, kilograms.

| Module | What it does | Needs a graphics card |
| --- | --- | --- |
| `stuff` | Weight, thickness, spreading and colour of blood, paints and milky fat | no |
| `fat` | How fast drops of oil rise, and when they tear | no |
| `trail` | `Scent`: how much blood is where, for noses. `Slick`: the film of oil on the surface | no |
| `cloud` | Moving water with up to four stuffs mixed into it | yes |
| `beads` | Drops of oil in a cloud: they rise, stretch, tear and join | yes |
| `picture` | Draws clouds and drops, and the shadow they throw | yes |

```rust,ignore
let tank = Tank::around(wound, Vec3::new(4.0, 2.5, 2.5), 64, false);   // false: open sea
let mut cloud = Cloud::new(&dev, &queue, tank, Water::SEA, &[Stuff::blood(55.0)], 200_000);
let picture = Picture::new(&dev, &queue, hdr_format);
let mut drawn = picture.drawn(&dev, &queue, &cloud, Care::PLAY);
// each frame
cloud.drift = current_at(cloud.tank().centre());
cloud.step(&dev, &queue, dt, &springs, &bodies);
picture.prepare(&dev, &queue, &mut enc, &cloud, &mut drawn, &shot, size, true);
// ... the solid scene, which may ask for the shadow: see SHADOW_WGSL ...
picture.draw(&dev, &queue, &mut enc, &cloud, &mut drawn, None, Some(&depth), &hdr);
```

- A `Spring` is a wound: where, how fast it squirts, how wide, how many m³/s, and how fast the animal
  itself moves (`going`). A `Mover` is a rounded cone of a body; water makes way for it and its wake
  tears the cloud. At most 32 of both together a step.
- `follow` moves the box after an animal; `forget` empties it. `room` is a budget: when it gets tight,
  parcels split later and the faintest go first. Each costs 104 bytes.
- `drift` and `turn` are the speed of the sea around the box and how it changes from place to place.
  The box goes with it.
- Draw it after the solid things and before the water's own haze.
- `SHEEN_WGSL` gives the colours of an oil film to the shader of your water surface.

## How it works

**The water** is worked out on a grid: central differences that neither make nor lose energy, a
multigrid pressure solver, viscosity that depends on what is mixed in, and Vreman's model for eddies
smaller than a cell when the sea is open.

**What is mixed in is not on the grid.** Blood spreads by itself more than ten thousand times slower
than water loses its speed, so its skins get far thinner than any cell. Old Flame's gas keeps its
smoke on the grid, which blurs it a little every step; good for smoke, wrong for this. Here the dye
is hundreds of thousands of parcels, each a Gaussian cloud whose shape the flow stretches exactly
(`FΣFᵀ`) and diffusion widens exactly (`+ 2D dt`). Long ones split. The idea of parcels that carry
their own stretching is that of Meunier and Villermaux's
[diffuselets](https://www.cambridge.org/core/journals/journal-of-fluid-mechanics/article/diffuselet-concept-for-scalar-mixing/55C193C77B79DEE29D0035B7CFA96127); the solver and code are our own.

**The picture** adds up the exact thickness of each parcel along the eye's way, in slabs of depth, in
eight bands of light: blood by the [measured absorption of haemoglobin](https://omlc.org/spectra/hemoglobin/),
paints by the law of Kubelka and Munk, so blue over yellow gives green. Sunlight is coloured by the
cloud it has come through.

**Holes narrower than a cell** are a round turbulent jet (Schlichting) that hands over to the grid
some cells on.

## Checked against

| What | Known | Here |
| --- | --- | --- |
| Eddies dying by viscosity, exact | 0.857 left | 0.852 |
| A puff in shear with diffusion, exact | spread 2.550e-5 m² | 2.534e-5 |
| Amount of dye while a drop tears | the same | the same to a hundredth |
| Falling drop, 1.7 mm, 15.7 kg/m³ heavier: depth where its ring breaks (Kobe University repository, 90009442) | 20 mm on average | lobes at 16 to 20 mm; one run |
| Oil drops of 1, 3, 5 mm rising | about 3, 8, 11 cm/s | about the same |

## How long it takes

Milliseconds a frame for water and picture together, `sea` with `Care::PLAY` at 1920x1080 and room
for 200,000 parcels, on GitHub's macos-15 runner (a slow virtual Apple card; runs differ by a third).
Nothing has been measured on a faster card yet.

| Cells along the box | ms |
| --- | --- |
| 48 | 19 |
| 64 | 19 to 27 |
| 96 | 50 |

A cloud that is not stepped or drawn costs only its memory, about 60 MB at 64 cells.

## Not exact, and not there

- Paint is 30 times as thick as water, but one push can only be so big: on fine cells thick paint
  flows as if it were thinner. Smaller steps bring it closer.
- The paints' colours are drawn by eye after common pigments. Shark blood is reckoned with 55 g of
  haemoglobin a litre, an estimate from the share of red cells in reef sharks (16 to 23 %).
- Blood does not clot. Drops of oil feel the water but do not push it.
- Bodies are rounded cones. The skin of slow water on them is a rule of thumb.

## See it

```sh
cargo run --release -p foreplay-ombre --features film --bin ombre -- --scene paint --out paint
cargo run --release -p foreplay-ombre --features film --bin ombre -- --scene sea --play --bench 120 --from 4
```

Scenes: `blood`, `paint`, `ink`, `fat` in a glass tank, and `sea`: a wounded shark swims through and
four seconds later another comes back. The sharks are not drawn; only their push is there.
