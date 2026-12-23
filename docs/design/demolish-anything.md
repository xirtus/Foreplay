# Demolish anything

Every building, bridge and monument in Foreplay must be able to come down. The wrecker is
`foreplay-hometown`; what it takes is Polymour's `BuildingModel`, unchanged. One adapter turns the
model (Y up) into the wrecker's parts, so a recipe never deals with physics.

## What a model must provide

1. **Real pieces.** Build what the builders built: columns, beams, slabs, wall panels, window
   frames, panes, tiles. Nothing solid stands in for a whole storey. Hollow things are made of
   their plates, not of one tube.
2. **Closed solids.** Every shape is a closed mesh. The weight comes from its volume and its
   `Stuff`, so an I-beam is drawn as an I and weighs like one.
3. **`Stuff` is what the piece is made of**, not what it looks like. Strength comes from it.
4. **`bears`** is true for what carries load down to the ground: columns, beams, slabs, load
   bearing walls, arch stones, trusses, main cables. Everything that only hangs on that is false:
   skin, windows, ornament, partitions, finishes.
5. **Bearing pieces touch.** Their boxes meet or overlap (a gap up to 4 mm still counts). The
   wrecker finds the joints itself and takes bolts, reinforcement or mortar from the two
   materials. Give a `Contact` only where boxes don't show the touch: arch and vault stones,
   leaning or curved pieces. Between two pieces that both have contacts only those count.
6. **Hung pieces sit near** what holds them, within 30 cm of a bearing piece or of another hung
   piece that is held.
7. **A way down for all.** Following touches from any bearing piece reaches the ground, which is
   at height 0 (whatever lies at or below it stands on it).
8. **`storey`** is set on every piece, with one `Storey` outline a floor.

Mortar is never a piece. It is the strength of the joint, and the drawn line between bricks.

## Sizes and numbers

| Piece | Cut it |
|---|---|
| Steel and concrete columns | every one or two storeys |
| Beams | column to column |
| Slabs | one a bay, up to about 9 m, not one a floor |
| Bearing walls | panels up to 3 m, a storey high at most |
| Brick walls | outer face as single bricks (`bears` false), behind it panels of about 1 m (`bears` true) |
| Stone skin, spandrels, windows | one a bay a floor, glass apart from its frame |
| Arches, vaults | the real stones |
| Main cables, ropes, rails | lengths of 1 to 3 m |
| Sheets: tin roofs, decks, underlay | 1 to 2.4 m |
| Cloth | squares of 0.5 to 1 m |

Near version: up to 20,000 bearing pieces and 60,000 in all. A model with more has to say which
part of it is the near one.

## What the first tower showed

30 Rockefeller Plaza (51,925 pieces, 16,979 of them bearing) was the first landmark to come down,
with a charge plan of four levels (`foreplay_hometown::charges::Plan`). Federal Hall, a stone
building, followed: such a house stands on its walls, so the plan cuts bearing walls as well as
columns. The rules held, and these made it work:

- Columns two storeys long, passing through the slab between, are fine.
- Slabs one a bay matter most: the falling block punches through them one by one. One slab a floor
  would catch it.
- A quarter of its joints had to be made stronger before it carried itself. That is done for you,
  so sizes of steel need not be exact.
- Skin and glass one a bay a floor come off as single pieces and are cheap: up to a fifty-thousandth
  of the building's weight each, they are worked out by themselves (`chips`).

## Taking finished models apart

Don't write your own step. `foreplay_polyamour::take_apart` separates parts that were put into one
mesh (`apart`) and cuts solid walls, piers, domes and mouldings into blocks (`cut`, with
`Blocks::default()` as a mason lays them and `Blocks::coarse()` for breaking); `BuildingModel::make_solid` closes open pieces and
fills in the contacts. Take apart first, because that empties the contacts.

## The check

```rust
#[test]
fn it_can_be_demolished() {
    foreplay_polyamour::demolish::demolishable(&my_landmark().unwrap()).unwrap();
}
```

`cargo run --release -p foreplay-polyamour --example demolish_check -- [id ...]` lists what is
wrong with each landmark, with the numbers of the first pieces, in under a minute for all.

## Houses that are planned in Hometown

`foreplay-homestead` and other `foreplay_hometown::Building`s are made of the wrecker's own parts
already (Z up) and need no `BuildingModel`. The other rules hold for them too.

## Far away

Keep the light version of the model as it is, with the same outside and the same storeys. The
wrecker breaks it storey by storey and swaps in the full pieces only near the action.
