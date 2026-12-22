# Hometown

Buildings made of what buildings are made of, so they can be lived in and taken apart.

![A house hit by a giant arm](../../docs/media/hometown/smash.jpg)
![A brick town house after three swings of a wrecking ball](../../docs/media/hometown/townhouse.jpg)
![A house cut open](../../docs/media/hometown/cutaway.jpg)

| Step | Module | What it does |
| --- | --- | --- |
| Brief to plan | `layout` | Storeys, size, rooms and doors for a house, flats, office, shop, hotel or school. Every room can be reached. |
| Plan | `model` | `Building`: storeys, rooms, walls, openings, roof, items. The one thing editors change. |
| Furniture | `furnish`, `items` | Beds, desks, computers, toilets, kitchens, plants, each built from boards, metal and cloth. |
| Construction | `assembly`, `frame`, `parts` | Studs, joists, rafters, wires, pipes, insulation, sheetrock, siding, glass and roof layers, with a fastener at every joint. |
| Editing | `edit` | `pick` turns a click into a thing, wall, room, storey or building; `Project` empties, refurnishes, repaints, splits, joins, moves, resizes or replaces it, with undo. `controls` lists what a target offers, for any screen. |
| Load and collapse | `solver`, `wreck` (feature `collapse`) | The standing structure is solved every step. Fasteners bend, then break; what comes off falls, piles up and goes to pieces. |
| Giant, quake, fire | `creature`, `Wreck::step(shake)`, `fire` | Our own giant walks in and swings, the ground shakes, or a room burns and the fire spreads. |
| Outside pieces | `Frame::face` | Hangs any number of bricks, slates and mouldings on the structure behind them; they jump off when it is hit. |
| Pictures | `render` (feature `render`) | Tessera instances, Matsynth solid materials, room lamps, sun, sky; `render::debris` adds Iguazu dust, crumbs, glass and sparks. |

```sh
cargo run --release -p foreplay-hometown --features render,collapse --example townhouse_smash -- --every 24
cargo run --release -p foreplay-hometown --features render,collapse --bin hometown -- --view street --view cut
cargo run --release -p foreplay-hometown --features render,collapse --bin hometown -- --usage office --storeys 4 --view room:bathroom
cargo run --release -p foreplay-hometown --features render,collapse --bin hometown -- --film arm --frames 180 --every 2
# also: --film giant, --film quake, --film fire
cargo test --release -p foreplay-hometown --features collapse
```

Metres, Z up. Strengths and burning points are our own round numbers, close to common building
practice; this is for games, not for engineering.

Measured on a 4-core cloud machine without a graphics card: a 12,909-part house plans and builds in
50 ms, costs 1 to 3 ms a step while it stands, and 100 to 150 ms a step while it falls. That is not
real time yet. The brick town house (32,603 parts, 23,043 of them bricks, slates and trim laid by
Polymour) takes about 90 s for a 7 s fall. Its pictures here draw every piece as a box, so the
windows look like boards.
