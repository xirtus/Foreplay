# foreplay-soil

Forest-floor dirt, the third sibling of `foreplay-snow` and `foreplay-sand`: green and brown,
mossy, layered and moist.

Every column of the `Soil` field holds the layers a soil pit in a damp wood shows, top down:

| Layer | What it is | Dry colour (Munsell) | Dry bulk density |
| --- | --- | --- | --- |
| moss | living feather-moss mat, 1 to 4 cm | 5Y 5/4 olive, greener when wet | 30 kg/m³ |
| litter (Oi) | whole fallen leaves | 7.5YR 5/4, each leaf its own | 60 kg/m³ |
| humus (Oe/Oa) | broken-down organic matter | 10YR 2/1 near black | 220 kg/m³ |
| topsoil (A) | loam darkened by humus | 10YR 4/3 | 1050 kg/m³ |
| subsoil (B) | iron-coated, lighter and warmer | 10YR 5/6 | 1400 kg/m³ |

- `dig` takes them off top down; the walls of a pit or trench show them as bands, because each
  layer's base stays where it was laid down.
- `spill` lays dug soil down as a loose heap that slumps to what its moisture lets it stand at
  (dry crumbs about 33°, damp clods about 40°, saturated soil runs).
- `press` is a foot (heel, arch, ball, tread): moss and litter crush, humus gives a little,
  mineral soil barely; crushed moss squeezes its water into the print and springs back over
  minutes.
- `step` rains on it: each surface soaks and dries by its own `foreplay-wetness` preset (moss
  holds far more than soil), the rest soaks down at the soil's own rate (forest humus takes
  100 mm/h, a trodden path or a print much less, the clay subsoil at the bottom of a pit a few
  mm/h) and what still lies on top runs to lower neighbours and pools.
- `mass` and `water` read the books back from the cells.

`SOIL_LOOK_WGSL` is the matching look: `soil_relief` (micro height: moss hummocks and cushions,
leaves lying over each other, clods and crumbs) and `soil_look` (colour, roughness, normal,
cavity, moss translucency and sheen) for a `SoilMix` of layers. It gives the dry surface; wet it
with `foreplay-wetness`'s `wet_look.wgsl`. `soil_forest_floor(p, n, pixel_m, wet_chart)` needs
no field, for terrain meshes that only know a world position and a normal.

```sh
cargo test --release -p foreplay-soil
cargo run --release -p foreplay-soil --features render --bin soilpatch -- --shots out --size 1920x1080 --samples 2
```

`soilpatch` ray-marches a 6 m patch at 1 cm (relief baked at 2.5 mm) and draws: the floor dry,
moss and leaves close up, a 45 cm trench and its heap, footprints in the moss, and the same
after 35 minutes of 25 mm/h rain. About 8 s a picture at 1080p on lavapipe.

Not yet: the shared `foreplay-lattice` `Ground` trait (so the Roller and Shovel work on dirt),
mud (saturated soil that flows), roots, fungi and twigs, and Rainline's ground using the look.
