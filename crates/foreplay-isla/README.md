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
# pictures: island, valley, midtown, colinas, viejo, medina, cupulas, main_street, jardines, playa
cargo run --release -p foreplay-tessera-scatter --example isla -- --view valley --size 1920x1080 --samples 2
```

The first start lays everything out, which takes minutes, and keeps the result in the temporary
folder; the next ones only grow the land. `ONLY="Medina,Midtown"` builds just those districts.

On foot, walls, steps and floors are read from the drawn triangles around you (`examples/isla/walls.rs`).

Every house that is repeated is a light form (`examples/isla/kit.rs`): its real pieces joined by
material, without what the open air does not reach, in up to five grades. The same recipes give
the piece-by-piece model for a building that is to be entered or broken; swapping it in is the
next step, as are rooms, cars and people. The numbers of people are what each district is planned
for.

Map picture: `cargo run --release -p foreplay-isla --example isla_map -- OUT.png 1024`.
