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
| Parked car | `parked::car_at_kerb(number, paint)` | a car from `foreplay-crumple` |

Everything is a `works::Works`: a `BuildingModel` (shapes and where they stand), a `Coat` (finish and
colour) for each piece, and the lamps. `Works::many` stands one thing in many places and keeps its
shapes once.

Axes: `x` along the track, `y` up from the top of the rail, `z` across, metres. `z = 0` is the row of
columns between the two tracks.

## The ground

Nothing is level. `Grade::over(&station, half, steepest, |x| height)` lays the street over any land,
smooths it as a street would be, and brings it to the head of both stairs. Use it with a TerrainForge
map: `|x| map.height(x, 0.0)`. `Grade::rolling` makes gentle swells when there is no land.

## Pictures

```sh
cargo run --release -p foreplay-metro --features render --bin metroshot -- OUT_DIR platform,street --size 1600x900 --samples 64
```

`metroshot OUT_DIR all` takes every view. `--eye x,y,z --at x,y,z --fov 50` looks from anywhere. They are
path traced on the processor, not a game frame; nothing here is in a level yet, and its speed on a
graphics card has not been measured.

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
