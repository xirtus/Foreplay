# foreplay-quarry

RockForge's volume cook. A rock is a solid with a history: split from its bed along joints, worn
where it stands proud, struck on its edges, cracked, pitted by weather. No scans, no textures.

```rust
let rock = quarry(&StoneSpec::new(Lithology::Granite, Vec3::new(1.2, 0.8, 1.0), 7))?;
```

From a saved recipe: `foreplay_core::rock_forge::cook_rock_volume(&recipe)`.

| `Rock` field | What it is |
|---|---|
| `lods` | closed meshes, finest first, about 5 times fewer triangles each. 36-byte vertices: position, normal, `uv` = bed hardness and freshness of the break, `aux` = openness |
| `footprint` | signed distance along the ground to the rock, metres, negative under it. Keep grass where it is above the blade's width |
| `top` | height of the rock's top, `NO_ROCK` beside it. Set moss and leaves down on it |
| `volume`, `reach` | cubic metres, and the largest distance of a vertex |

Rock kinds: granite, sandstone, limestone, basalt, slate, gneiss. Knobs on `StoneSpec`: size, share
buried, wear (0 fresh, 0.5 field stone, 1 river cobble), chips, cracks, steps, relief, bed, cells.

**Basalt columns.** `columns::ColumnSpec` grows a cliff face or a sea stack of columns, block by
block (cards `rock.columns` and `rock.column_stack`). Sizes and numbers of sides spread as measured
at the Giant's Causeway (Goehring and Morris 2008); the spacing of cross joints is a guess.
`kinds::columns` tells a game where each column stands and how high, to walk on.

**Look.** `ROCK_LOOK_WGSL` has `rock_look(RockAt) -> RockSkin`: colour, normal, roughness and moss
cover at a point. Every name starts with `rock_` and it binds nothing.

**Pictures.** A small path tracer, on any GPU or lavapipe:

```
cargo run --release -p foreplay-quarry --features render --bin rockshot -- OUT.png \
  granite:1,.65,.8:1:x=-.7 sandstone:1,.55,.8:5:x=.7,lichen=.5
```

**Cost.** Cooking takes about 2 to 4.5 s for a boulder at 144 cells on 4 cores and 0.6 s for a
72-cell pebble. Cook at load or bake; it is not a per-frame job.

Used by `foreplay-soil` for its field stones and pebbles.

## On the shelf

`foreplay_quarry::kinds::stock(&mut shelf)` puts eight stones (granite, sandstone, limestone,
basalt, slate, gneiss, river cobbles, scree) on the shelf of `foreplay-bouquet`, with dials for
size, roundness, height, layers, chips, cracks, roughness, how deep they sit and colour. Paint
them on a map with `foreplay_bouquet::fill`. A draft for a moving slider takes about 0.3 s, the
finished stone 2 to 6 s.
