# Old Flame

Fire, smoke, dust, explosions, fire breath, and what they do to steel. MPL-2.0. Metres, Y up,
seconds, kilograms, kelvin.

| Module | What it does | Needs a graphics card |
| --- | --- | --- |
| `gas` | A box of moving air that burns, swells, rises and carries soot and dust | yes |
| `blast` | One explosion: what it feeds the gas, and the pressure wave as numbers | no |
| `breath` | A jet of fire, and how hot it is where | no |
| `steel` | How hot a member gets, the strength it has left, its glow | no |
| `frame` | Masts, trusses and girders that bend, buckle, tear and drip | no |

```rust
let mut gas = Gas::new(&dev, Room::on_ground(Vec3::ZERO, Vec3::new(44.0, 52.0, 44.0), 112));
gas.nature = Nature::sized(18.0);                 // about how big the fire gets, in metres
gas.step(&dev, &queue, 1.0 / 60.0, &sources, &puffs);
let volume = gas.volume();                        // draw it with foreplay-veil
```

- Up to 64 `Source`s (balls and cones of burning or dusty gas) and 16,384 `Puff`s (falling pieces,
  brands) a step.
- **Use little dust.** 20 to 50 g per kg of air looks solid. Ten times that falls like water instead
  of billowing. What drives the cloud of a falling building outwards is the air its floors squeeze
  out: say so with `Puff::drags`.
- `Blast::push` gives the impulse on a wall or piece for a step of any length.
- `Room::cell` should be a fifteenth of the width of the smallest source or less.

## How it works

A staggered grid in bricks of 8 x 8 x 8 cells, of which only those that hold something and their
neighbours are worked on. Heat, soot, fuel, dust and used-up oxygen move with the MacCormack scheme.
Burning needs fuel, oxygen and heat in one place, so a big fireball burns on its outside. The gas law
turns heating into new volume. A multigrid cycle takes the divergence out. Strength and heating of
steel follow EN 1993-1-2.

## See it

```sh
cargo run --release -p foreplay-flame --features film --bin flame -- --scene petrol --out petrol
cargo run --release -p foreplay-flame --features film --bin flame -- --scene petrol --bench 120
crates/foreplay-flame/web/build.sh          # the same scenes live in a browser
```

Scenes: `petrol`, `fire`, `breath`, `collapse`. The tower in `collapse` is a plain block that sinks
into its own dust; real buildings are `foreplay-hometown`'s work.

## Speed

Milliseconds a frame at 1280x720, averaged over 90 frames, on the Apple graphics card of a GitHub
Mac runner (`Apple Paravirtual device`, Metal; a shared, virtual card, so slower than the same chip
in a Mac of your own). Gas and fire are drawn at half width and height, then enlarged.

| Scene | Cells across | Gas | Picture with its light | Together |
|---|---|---|---|---|
| petrol explosion | 64 | 6.0 | 10.3 | 16.3 |
| petrol explosion | 96 | 11.1 | 14.4 | 25.5 |
| petrol explosion | 128 | 16.9 | 22.1 | 39.0 |
| fire breath | 64 | 6.8 | 29.0 | 35.9 |
| fire breath | 128 | 8.1 | 31.7 | 39.8 |
| falling tower | 64 | 7.1 | 12.5 | 19.6 |
| falling tower | 128 | 7.6 | 11.9 | 19.5 |

60 frames a second needs 16.7. Drawing the fire breath is the slowest part. Not measured on any
other card. The workflow `flame-bench` repeats these on every change.

## Not there yet

Struts of a frame do not collide. Fire does not spread to things by itself: ask a `Member` or your
own material when it is hot enough and add a `Source`. The pressure wave does not bend round corners.
