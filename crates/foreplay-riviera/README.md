# Riviera

The harbour town of Fernbank Island, grown piece by piece with Polymour's kits: real pieces, each a closed solid of
one stuff, that come apart like any landmark.

| Card on Bouquet's shelf | What it grows | Settings |
| --- | --- | --- |
| `riviera.fountain` | steps, carved basin, tile floor, dolphins or a leafy column, shell bowls | width, height, middle, basin, bowls, steps, rim, carving, age, colour |

`kinds::stock(&mut shelf)` puts them on the shelf. `Grown::native` holds a `Fountain` with its `BuildingModel`, the
still water, and the lines along which water falls. `bake::bake` turns a model into one mesh with the light that corners
lose already in it.

## A level names roles, not shapes

Fernbank's level code only says where "harbour.fountain" stands. `crates/foreplay-showcase/data/riviera.json` says which
card and which settings that is. To try another builder or another look, change that line.

## A picture in seconds

```
cargo run --release -p foreplay-riviera --example coastshot -- OUT.png --what harbour
cargo run --release -p foreplay-riviera --example coastshot -- OUT.png --what town --at 0,1.2,0 --from 20,12,5
```
