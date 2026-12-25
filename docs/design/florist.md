# Florist and Bouquet: placing anything on a map

**Florist** is the tool a person uses. **Bouquet** is the interface behind it that every builder
plugs into. Together they put any system Foreplay can grow on any map, and keep it changeable.

```sh
cargo run --release -p foreplay-florist --features app            # its own window
cargo run --release -p foreplay-florist --features app -- my.florist.json
cargo run --release -p foreplay-florist --features app -- --land coast --map country   # 4 km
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

**Everywhere** in the bar below plants what is picked all over the map.

### Rules of one's own

A beginner never meets them. They are on the right under **More rules**, **Write your own**: one
short formula each for how many, how big and which way things face.

| Formula | What it does |
|---|---|
| `slope < 20 and noise(30) > 0.4` | only on gentle ground, in clouds about 30 m wide |
| `road > 8 and not in("Village")` | away from roads, and not inside the patch called Village |
| `smooth(0, 4, gap)` | thinner close to bigger things |
| `1 - 0.7 * smooth(20, 60, height)` | for how big: smaller higher up |
| `to_road + 180` | for facing: with the back to the road |

True is 1 and false is 0. **Words you can use** lists all of them. A mistake is told in words ("I
don't know "slop". Did you mean "slope"?"), and the last good rule holds until the new one is
whole. Renaming a patch renames it in the rules of the others. In code they are the texts in
`Rules::own`, read by `foreplay_bouquet::Formula`.

### Areas: ground that means something

The family **Areas** is painted like a meadow and shows nothing in the game: people relax, play,
meet, eat, sleep or work here, quiet, danger, animals live here. The tool tints them; **Areas** in
the bar hides the tint. **Keep this free** is one too: nothing else is planted there.

A game asks what a place is for:

```rust
let areas = foreplay_bouquet::Areas::of(&plan, &shelf());   // or world.areas
let calm = areas.much("area.relax", at);                    // 0 to 1, fades at a soft edge
for (area, much) in areas.at(at) { /* area.kind, area.name, area.bounds, area.pick.settings */ }
```

Another crate adds its own with a `Kind` of `Family::Areas` that grows `Grown::default()` and has
the settings of `foreplay_bouquet::area::settings()`, and more if it likes.

### Large maps

**Map** offers 300 m, 1 km, 2 km and 4 km. Making the land takes 3 seconds for the smallest and
about a minute for the largest; one can go on working on the old map until then. On the larger ones
things grow only around the viewer: grass near by, trees as far as 2 km. The same things stand
there whichever way one comes (`whichever_way_one_comes_the_same_things_stand_there`). **How far
things grow** in the Map menu trades distance for speed.

Measured on 4 cores: 257,000 trees placed over 4 km in 1.7 s, and about half a second to grow
on after 16 m of walking through trees, rocks and flowers.

## Using a saved map in a game

No window or graphics card is needed to grow it:

```rust
use foreplay_florist::{stock::shelf, world::{Grower, Job}};

// `near` is None for everything at once, or the viewer on a large map: ask again as they move
let world = Grower::new(shelf()).grow(&Job { plan, map, held: None, near: None });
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
- On the 4 km map there is a point of land every 2 m, so far-off trails look a little rough.
- Where small things that go first (rocks) are not grown yet, what gives way to them (trees) stands
  too, and a few vanish when one comes near.
- Things are placed, not simulated: animals stand still.
- The tool does not write into `foreplay-ir` scenes yet; its own file is the source.
