# foreplay-metro

A New York underground line and the city on top of it, all of real parts, drawn by code: a stainless
steel car with its whole interior, a tiled station with mosaics, the tunnel and its track, stairs to
the street, and streets of iron-fronted lofts, brick lofts and tenements that go on to the horizon.

No 3D model, texture or drawing by anyone else is in here. The station, the shops, the posters and
the line map are our own; no operator's or maker's name or mark is used.

| Part | Call | What you get |
|---|---|---|
| Car | `car::car(&CarSpec)` | fluted steel body, doors that open by a number from 0 to 1, benches, poles, line map, lamps, cab, trucks with motors and shoes |
| Station | `station::station(&StationSpec)` | two platforms, tiles one by one, mosaic name and frieze from any name, columns, roof, turnstiles, benches, stairs |
| Track | `rails::both_tracks(from, to)` | the shared track of `foreplay-rail`, with the third rail and its cover |
| Tunnel | `tunnel::tunnel(bents)`, `tunnel::signal(on)` | steel frame every 5 ft, concrete arches, cables, bulbs |
| Street and city | `street::city(&CitySpec, &StationSpec, &Grade)` | setts, kerbs, pavements, stair railings, lamps, signals, houses; places for cars and trees |
| Goods for a shop | `goods::window`, `goods::room` | sixteen trades, each with its own stock |
| One house | `building::building(&BuildingSpec::pick(seed, width, depth))` | front, rooms, shop, fire escape, roof, water tank |
| House far off | `building::far_building` | the same house in a few hundred pieces |
| The line | `line::Line::new(&LineSpec)`, `line::works` | two stations, a curving, rising tunnel between them, and two tails alike, so that a train can go round for ever |
| To knock down | `building::whole`, `station::station_whole`, `tunnel::tunnel_whole` | the same things in every piece they are built of, see below |
| Parked car | `parked::car_at_kerb(number, paint)` | a car from `foreplay-crumple` |

Everything is a `works::Works`: a `BuildingModel` (shapes and where they stand), a `Coat` (finish and
colour) for each piece, and the lamps. `Works::many` stands one thing in many places and keeps its
shapes once.

Axes: `x` along the track, `y` up from the top of the rail, `z` across, metres. `z = 0` is the row of
columns between the two tracks.

## Play

```sh
cargo run --release -p foreplay-metro --features play --bin metro
```

Walk down from the street, through the turnstiles, onto a train, along the line and up into another
street. Click to look round; W A S D walk, Shift runs, Space jumps and climbs, C ducks, F11 fills the
screen, + and - set the detail, Esc lets go. `--check` plays it through without a picture, `--film DIR`
films that walk with its sound (`--from`, `--to` seconds, `--rate`, `--size`), and `--shots DIR` takes
still pictures (`--at x,y,z --to x,y,z` for one of your own).

The first start builds the level and measures its light, which takes from ten minutes to half an hour;
after that it is read from the cache folder in about a second (1.3 GB). `--quick` measures the light
roughly in a few minutes, with blotches.

- `level::Level` two neighbourhoods, line and car as one place; `bake` measures the light by path tracing
  into grids of points and mirror pictures; `cook` cuts shapes into runs with five levels of detail;
  `pack` keeps the tables.
- `draw::Renderer` lets the card choose what to draw. `paint.wgsl` is `paint.rs` once more: change both.
- `ride::Trains` runs one train on each track with `foreplay_rail::ride`; `walk` makes the ground for feet
  out of the pieces that are drawn; `play::Game` puts the shared `Avatar` into it; `sound` makes every
  sound from formulas.

Not there yet: people, moving road traffic, turnstile arms that turn, houses to go into. Lamplight is
measured beforehand and does not change when something is moved; light from passing trains casts no
shadows. The frame rate on a real graphics card has not been measured.

## The grand station

`--grand` opens another place: Crown Square, a station as proud cities built them about 1904, kept as
if it had opened this morning. A ticket hall under a tiled dome with a leaded skylight, an oak booth,
bronze gates and lamps, a stair under a barrel vault, and a platform on a sharp bend below eleven
vaults of herringbone tile with mosaic lunettes, marble, chandeliers and benches. A train of three
wooden cars (mahogany, clerestory, coloured glass, cane seats) calls there and runs round a loop of
628 m, so one gets on, rides once round and gets off where one began.

```
cargo run --release -p foreplay-metro --features play --bin metro -- --grand
```

`grand::grand(name)` builds the station, `coach::coach(open)` a car, `laying` sets tiles, tesserae,
herringbone, lead and mouldings on any curved surface. Every tile and stone is a solid of its own with
its own joint, tilt and shade. Nothing in it is a copy: name, pictures and patterns are invented. The
sources it learned from are at the end.

## Whole houses

`building::building` is the light house of the street. `building::whole` is the same house with all that
is behind the plaster: brickwork in blocks behind a face of single bricks, joists, girders, posts, two
layers of boards, partitions, stairs, chimneys. It follows the project's rules for things that can be
demolished: every piece is a closed solid of one material, those that bear touch each other down to the
ground, `storey` and `storeys` are filled in. Make it when a house is about to be hit, and use the light
one for the rest. 22,000 to 58,000 pieces, 6,000 to 11,500 of them bearing. `solid` closes, cuts and checks.

## The ground

Nothing is level. `Grade::over(&station, half, steepest, |x| height)` lays the street over any land,
smooths it as a street would be, and brings it to the head of both stairs. Use it with a TerrainForge
map: `|x| map.height(x, 0.0)`. `Grade::rolling` makes gentle swells when there is no land.

## Pictures

```sh
cargo run --release -p foreplay-metro --features render --bin metroshot -- OUT_DIR platform,street --size 1600x900 --samples 64
```

`metroshot OUT_DIR all` takes every view. `--eye x,y,z --at x,y,z --fov 50` looks from anywhere. They are
path traced on the processor, not a game frame.

On Linux the `render` feature needs `libudev-dev` and `libasound2-dev`, because Flora's trees bring them in.

## Where the sizes come from

| Size | Value | Source |
|---|---|---|
| Car over couplers, width, height | 18.36 x 3.048 x 3.682 m | [R32 car](https://en.wikipedia.org/wiki/R32_(New_York_City_Subway_car)) |
| Floor over the rail, doorway, seats | 1.146 m, 1.143 m, 50 (ours 48) | same |
| Clear height, column to wall | 12 ft 8 in, 14 ft 3 in | [Design of Structure and Track](https://www.nycsubway.org/wiki/Chapter_04._Design_of_Structure_and_Track) |
| Steel frame every 5 ft, arches between | | same |
| 100 lb rail, 6 by 8 in ties, 150 lb covered third rail | | same, and the 1929 article on concreted track on that site |
| Truck centres 13.59 m, wheelbase 2.083 m, wheel 0.864 m | | from memory, not checked against a drawing |
| House lots 25 ft wide, storey heights, street widths | | usual for the district, not one surveyed street |

Compared side by side with photographs (looked at only; none are in the repository):

- Inside of the car, with three pictures of preserved cars of 1964 and 1966: walls, ceiling, benches,
  heater boxes, bent arm rests, rails, sign plate and doors were redrawn after them.
- Front of the car, with one picture: gates, chains, one headlamp a side, raised sign panel, flutes.
- Name tablets, with one picture of a station of 1904: letters are now two courses of stones bent
  along each stroke, in a ground of broken rows. Border and colours stay our own.
- Not compared: the underside of the car, the station's roof and stairs, the houses.

The grand station and the wooden car: City Hall station of 1904 (platform on a curve of 147 ft radius,
tile vaults of the Guastavino kind, leaded skylights, chandeliers, a vaulted mezzanine with an oak
booth; ours has a wider bend and two tracks) and the wooden cars of the elevated lines (49 ft long,
8 ft 9 in wide, clerestory roof, rattan seats, bare bulbs, gates or closed platforms), after
nycsubway.org, the New York Transit Museum's page on the BU cars, and Wikipedia's article on the station.
