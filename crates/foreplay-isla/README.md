# Isla

The one island where everything the engine builds comes together. X runs east, Z south, Y up, in
metres; the sea is at zero and the middle of Midtown at the origin.

```rust
let isla = Isla::grow(&IslaSpec::default())?;
isla.height(x, z);              // ground, or sea bed
isla.district(Vec2::new(x, z)); // where am I?
isla.map.land.routes;           // motorway, shore road, mountain road, dirt roads, named trails
isla.map.land.paths;            // bike, animal and climbing paths the land found by itself
```

| District | Built of |
| --- | --- |
| Midtown | New York towers, brownstones and lofts |
| Las Colinas | San Francisco houses on steep streets |
| Barrio Viejo | Paris, London and Berlin rows |
| Medina, Cúpulas | Moroccan lanes; the great mosques |
| Main Street, Los Jardines | an 1890s town; houses with gardens |
| Playa Larga, Los Campos | beach town; farms |

`src/plan.rs` holds the outlines and roads, `src/shape.rs` the form of the land before TerrainForge
carves it. The ground under a district is eased after the carving, so it rolls but can be built on.

The crate itself holds land and plan. What stands on them is laid out by the `isla` example of
`foreplay-tessera-scatter`: about 3,400 houses and 20 landmarks from the Polymour, Homestead and
townhouse sets, with streets, blocks and lots (`examples/isla/town.rs`), road surfaces, bridges, sea and
forest (`examples/isla/land.rs`).

```sh
# fly over it and walk in it: click to look, W A S D, Space and C, Shift, F to walk, 1 to 9 districts
cargo run --release -p foreplay-tessera-scatter --example isla -- --view window --size 1600x900
# B goes to the block with the car, E gets in and out: W S A D and Space drive it,
# G calls our giant, Big Crush, to the house, T holds a torch to it, R builds it up again
# pictures: block (the car drives into the house), giant (it comes to the house), fire (the house burns), island, valley, midtown, colinas, viejo, medina, cupulas, main_street, jardines, playa
cargo run --release -p foreplay-tessera-scatter --example isla -- --view valley --size 1920x1080 --samples 2
```

The first start lays everything out, which takes minutes, and keeps the result in the temporary
folder; the next ones only grow the land. `ONLY="Medina,Midtown"` builds just those districts.

The block (`examples/isla/action.rs`) is a house beside a street with all its real pieces, about 47,000
of them, and a car from `foreplay-gameplay`, tied together by `foreplay_hometown::block`. The car can go
anywhere on the island, but so far only that house stops it and breaks.

People and cars near the eyes are Eris's own (`examples/isla/life.rs`): she runs the whole island
on a thread beside the window, and up to 72 people and 28 cars near by get a body. Ten people take
turns in it, with the skin, eyes, brows and hair they have in the game and loose garments
(`folk.rs`), and eight cars of `foreplay-crumple` with every part, see-through windows and somebody
at the wheel (`cars.rs`). `--view life` takes five pictures of a morning; `ONLY="Las Colinas"`
builds and visits that district alone. The sun in the window does not follow the time of day yet.

On foot, walls, steps and floors are read from the drawn triangles around you (`examples/isla/walls.rs`).

Every house that is repeated is a light form (`examples/isla/kit.rs`): its real pieces joined by
material, without what the open air does not reach, in up to five grades. The same recipes give
the piece-by-piece model for a building that is to be entered or broken; swapping it in is the
next step, as are rooms, cars and people. The numbers of people are what each district is planned
for.

## Who lives where

`town::town()` is the same island as plain data, for whoever puts people, traffic or rents on it
(no graphics needed): every building with a lasting number, address, use, footprint, floors, front
door and place along its street; the streets as junctions and the roads between them, with width,
speed limit and whether one can walk there; woods, meadows, ridges, fresh water and beaches as
outlines.

```rust
let t = town::town();
let lot = &t.lots[0];              // address, what, size, floors ...
let road = &t.roads[lot.road as usize];
let from = t.junctions[road.ends[0] as usize];
```

What a building is used for is a guess from its form and place. Where steep ground breaks a street
off, a lane or path called "Senda" goes on to the next one; it is only in the data, not drawn. The
list is `data/town.json`; after changing the layout write it again and run the crate's tests:

```sh
cargo run --release -p foreplay-tessera-scatter --example isla -- --view lots
```

Map picture: `cargo run --release -p foreplay-isla --example isla_map -- OUT.png 1024`.
