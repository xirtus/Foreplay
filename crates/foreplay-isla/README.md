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

Not there yet: buildings, bridges (long high stretches are marked `bridge` on their stations),
and the surfaces of the roads. The numbers of people are what each district is planned for.

Map picture: `cargo run --release -p foreplay-isla --example isla_map -- OUT.png 1024`.
