# Hometown

Buildings made of what buildings are made of, so they can be lived in and taken apart.

![A house hit by a giant arm](../../docs/media/hometown/smash.jpg)
![A brick town house in the studio, every brick, slate and sash a piece of its own](../../docs/media/hometown/townhouse-studio.jpg)
![The same house after three swings of a wrecking ball](../../docs/media/hometown/townhouse.jpg)
![Big Crush, our own giant, brings a fist down on the roof](../../docs/media/hometown/big-crush.jpg)
![Flames climb out of the windows and roll under the eaves](../../docs/media/hometown/fire.jpg)
![The studio: a room selected in a house with its upper floor lifted off](../../docs/media/hometown/studio.jpg)
![A house cut open](../../docs/media/hometown/cutaway.jpg)

| Step | Module | What it does |
| --- | --- | --- |
| Brief to plan | `layout` | Storeys, size, rooms and doors for a house, flats, office, shop, hotel, school or brick town house. Every room can be reached. |
| Plan | `model` | `Building`: storeys, rooms, walls, openings, roof, items. The one thing editors change. |
| Furniture | `furnish`, `items` | Beds, desks, computers, toilets, kitchens, plants, each built from boards, metal and cloth. |
| Construction | `assembly`, `frame`, `parts` | Studs, joists, rafters, wires, pipes, insulation, sheetrock, siding, glass and roof layers, with a fastener at every joint. |
| Editing | `edit` | `pick` turns a click into a thing, wall, room, storey or building; `Project` empties, refurnishes, repaints, splits, joins, moves, resizes or replaces it, with undo. `controls` lists what a target offers, for any screen. |
| Load and collapse | `solver`, `wreck` (feature `collapse`) | The standing structure is solved every step. Fasteners bend, then break; what comes off falls, piles up and goes to pieces. |
| One block | `block` (feature `block`) | A building, a car, fire and the giant in one place: the car breaks what cannot stop it and pays with speed and dents, a burning car lights the house, a burning house cooks the engine, the giant's foot flattens the car. |
| Bits in flight | `chips` | Bricks, slates and short boards on their own: they bounce, slide and tumble against solid parts, limbs and the ground, but not against each other until one lies still. |
| Giant, quake, fire | `creature`, `Wreck::step(shake)`, `fire` | Our own giant walks in and swings, the ground shakes, or a room burns and the fire spreads. |
| Fire you can see | `render::gas` | Heat, soot and unburnt gas flow through the building on the graphics card: they burn where they find air, burst out of windows, roll under eaves and are held back by walls that still stand. |
| Whole disasters | `render::disaster` | One of the above with its pieces, smoke and dust kept in step: `step`, `show`, `draw`. |
| Studio | `studio` (feature `studio`) | The picture, the controls for what you clicked, ways to look in, and the disasters. Give it egui input and a texture, from a window or an editor pane. |
| Outside pieces | `Frame::face` | Hangs any number of bricks, slates and mouldings on the structure behind them; they jump off when it is hit, and drop off when what holds them falls, tumbles or lands. |
| Shapes of their own | `Part::own`, `render::Painter::set_shapes` | Any part can be drawn as its own mesh (a sash, a moulding, a railing) instead of a box; when it breaks, broken shapes take over. |
| Brick town house | `townhouse`, `render::brickwork` (feature `brickwork`) | Three floors and an attic, 5 to 14 m wide, with the outside laid piece by piece by Polymour from the Tessera example's recipe. |
| Pictures | `render` (feature `render`) | Tessera instances, MapSynth solid materials, room lamps, sun, sky; `render::debris` adds Iguazu dust, crumbs, glass and sparks. |
| Rubble | `render::shapes`, `Painter::litter` | Fallen bricks keep their shape with chipped corners, some snapped in half, mortar still on them; pieces carry dirt and soot; dust and up to 50,000 crumbs build up on the ground where they lie. |

```sh
# the studio: click to select, click again for the larger thing, drag to turn, scroll to come closer
cargo run --release -p foreplay-hometown --features app --bin hometown-studio -- --usage townhouse
cargo run --release -p foreplay-hometown --features brickwork,collapse --example townhouse_smash -- --every 24
# any landmark of the building kit, its lowest columns cut; --out records it for other renderers
cargo run --release -p foreplay-hometown --features landmark,collapse --example demolition -- --id 30_rockefeller_plaza --seconds 13 --out DIR
cargo run --release -p foreplay-hometown --features render,collapse --bin hometown -- --view street --view cut
cargo run --release -p foreplay-hometown --features render,collapse --bin hometown -- --usage office --storeys 4 --view room:bathroom
cargo run --release -p foreplay-hometown --features render,collapse --bin hometown -- --film arm --frames 180 --every 2
# also: --film giant, --film quake, --film fire
cargo test --release -p foreplay-hometown --features studio
```

Metres, Z up. Strengths and burning points are our own round numbers, close to common building
practice; this is for games, not for engineering.

Measured on a 4-core cloud machine without a graphics card: a 12,909-part house plans and builds in
50 ms, costs 1 to 3 ms a step while it stands, and 100 to 150 ms a step while it falls (timed before `chips`). That is not
real time yet, so the studio shows disasters slower than life there and says how much. The fire's gas
adds about 150 ms a step on that machine; none of this has been timed on a graphics card. The brick
town house has about 34,000 parts, 24,500 of them bricks, slates and trim. While it falls,
single bricks, slates and short boards (`chips`, about four in five of what moves) each meet the world by
themselves, on every core, and rapier only carries the bigger pieces. The whole 9.8 s fall takes 33 s to
work out there at 60 steps a second: about 50 ms a step while it breaks up, 63 ms at the worst and 38 ms
once the rubble lies, where real time needs 17.

30 Rockefeller Plaza (51,925 pieces, 256,000 t) falls in about 9 s of its own time. On that machine
a step takes 95 to 205 ms on average while it falls and 280 ms at the worst, so it is far from real
time there.

![The brick town house comes down between its neighbours](../../docs/media/hometown/townhouse-smash.jpg)
