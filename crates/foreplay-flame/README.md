# Old Flame

Fire, smoke, dust, explosions, fire breath, and what they do to steel. MPL-2.0. Metres, Y up,
seconds, kilograms, kelvin.

| Module | What it does | Needs a graphics card |
| --- | --- | --- |
| `gas` | A box of moving air that burns, swells, rises and carries soot and dust | yes |
| `flakes` | Burnt scraps and splinters that ride the gas, glow and turn to ash | yes |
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
- `Flakes::step` after `Gas::step`, `Flakes::draw` after `Veil::draw`: up to 16,384 `Flake`s. Give one a
  high `sinks` and it is a splinter that flies on by itself.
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

Scenes: `petrol`, `fire`, `breath`, `collapse`, `eiffel`. The tower in `collapse` is a plain block that sinks
into its own dust; real buildings are `foreplay-hometown`'s work.

`eiffel` brings a fire whirl down out of a storm cloud onto the Eiffel Tower. Polymour's model of
the tower is baked into a small file first; without it the scene shows the frame alone.

```sh
cargo run --release -p foreplay-polyamour --example eiffel_bake -- eiffel.bin
cargo run --release -p foreplay-flame --features film --bin flame -- --scene eiffel --iron eiffel.bin --seconds 18 --out eiffel
```

The tower gives way as a `Frame` of 34 levels with four joints each, loaded and stressed about like
the real one (10,000 t, some 55 MPa in the chords). `iron.rs` hangs the 121,000 triangles of the
lattice in the cells of that frame. The iron heats `eiffel::HURRY` (180) times faster than it would,
and the whirl's heat on the iron follows its shape, not the gas on the card. Its paint burns: that is
where the black smoke and the flakes come from. The flakes high up are drawn bigger than life, up to
2.2 m, or nothing of them would show, and the first ash reaches the camera far too early.

## Wind

One wind blows through everything: `foreplay_ground::Air` (guide: `docs/design/air.md`).

```rust
air.puffs.extend(blast.draft());           // once, when it goes off
air.puffs.extend(breath.draft(t, t + dt)); // every step
air.puffs.push(draft::fire(at, 2.0, 25_000.0)); // once, for a fire that stays
air.step(dt);
gas.feel(&air);                            // gusts, whirls and other fires' blasts
```

People, cloth and leaves feel fires and blasts through `air`, and a tornado turns an open fire into
a fire whirl. A box leaves out the wind of its own fires, which it has already.

## Speed

Milliseconds a frame at 1280x720, averaged over 90 frames, on the Apple graphics card of a GitHub
Mac runner (`Apple Paravirtual device`, Metal; a shared, virtual card, so slower than the same chip
in a Mac of your own). Gas and fire are drawn at half width and height, then enlarged.

| Scene | Cells across | Gas | Picture with its light | Together |
|---|---|---|---|---|
| petrol explosion | 64 | 4.9 | 8.9 | 13.7 |
| petrol explosion | 96 | 9.0 | 12.2 | 21.3 |
| petrol explosion | 128 | 13.9 | 20.1 | 34.0 |
| fire breath | 64 | 3.8 | 9.8 | 13.6 |
| fire breath | 128 | 6.1 | 13.1 | 19.2 |
| falling tower | 64 | 4.0 | 9.3 | 13.3 |
| falling tower | 128 | 5.3 | 8.9 | 14.2 |

These runners differ: an earlier run of the same explosion and tower code took 15 to 50 % longer.
60 frames a second needs 16.7. `eiffel` takes 32 (64 cells) to 37 (128) over its first six seconds, 24 to
29 of it for the picture; its black smoke comes later and is not in that. The table was measured before the shared wind joined in, and on no
other card. The workflow `flame-bench` repeats these on every change.

## Not there yet

Struts of a frame do not collide. Fire does not spread to things by itself: ask a `Member` or your
own material when it is hot enough and add a `Source`. The pressure wave does not bend round corners.
