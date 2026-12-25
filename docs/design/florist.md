# Florist and Bouquet: placing anything on a map

**Florist** is the tool a person uses. **Bouquet** is the interface behind it that every builder
plugs into. Together they put any system Foreplay can grow on any map, and keep it changeable.

```sh
cargo run --release -p foreplay-florist --features app            # its own window
cargo run --release -p foreplay-florist --features app -- my.florist.json --land coast
```

In the editor it is the tab **Florist (place anything)**.

## Using it

1. Pick a card on the left. The shelf can be searched ("beech", "arch", "horse").
2. Paint, draw a line, or click for one. The tool picks the mode that suits the thing.
3. Change it on the right: how many, how big, its own sliders, colours, materials, seasons.
4. **Hand** moves, turns, grows or removes a single thing. That change stays when the rest regrows.
5. **Swap** puts another kind in the same places. **Mix something in** adds a second kind.

Things make room for each other: trees leave the road free, flowers leave the house free. When
nothing can grow at a spot the tool says why and offers to grow it there anyway.

## Using a saved map in a game

No window or graphics card is needed to grow it:

```rust
use foreplay_florist::{stock::shelf, world::{Grower, Job}};

let world = Grower::new(shelf()).grow(&Job { plan, map, held: None });
for patch in &world.planted { /* models and where they stand */ }
```

`plan` is a `foreplay_bouquet::Plan`, the field `plan` of the saved file, `map` an `Arc<foreplay_florist::map::Map>`.
`world.map` is the land with roads, hills and level house grounds laid in it.

## Adding a builder

Implement `foreplay_bouquet::Kind` and add it in `crates/foreplay-florist/src/stock/mod.rs`:

| Part | What it says |
|---|---|
| `card` | id, name, family, words to search for |
| `settings` | dials, choices, switches and colours; `front()` for the few a beginner needs |
| `habits` | how it is drawn, on what ground, how steep, how deep, how far apart |
| `grow` | the shape at several levels of detail, for a seed; coarser when `ask.draft` is set |

A colour that only dyes, and a dial marked as such, changes nothing about the shape, so the tool
recolours without growing again. Then draw its card: `florist --cards DIR`, look at the sheet, and
copy `cards.jpg` and `cards.txt` into `crates/foreplay-florist/assets/`.

`crates/foreplay-florist/tests/shelf.rs` tries every kind at the ends of its dials.

## Replacing a system with a better one

| Case | What to do | What happens to old maps |
|---|---|---|
| Better version, same id | raise `Kind::edition` | the new one grows in the same places; `Plan::renewed` lists it |
| New id takes over | `Shelf::retire(old, new)` | the old name grows the new kind |
| A person chooses another | `Plan::swap(shelf, from, to)`, or Swap in the tool | places, hand edits and settings that both have (same key and unit) stay |

A swap keeps every place as long as the new kind needs less than twice the room of the old one. An
oak wood in place of a poppy field takes the room it needs, and some places are lost.

## Limits

- The picture has been drawn on a software renderer only; frame times on a real card are not measured.
- Things are placed, not simulated: animals stand still.
- The tool does not write into `foreplay-ir` scenes yet; its own file is the source.
