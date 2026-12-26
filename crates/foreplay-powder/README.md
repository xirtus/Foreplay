# Powder

A mountain where the snow has weight, depth and a memory, and everybody on it skis because of what the snow
does to them. It is not a game yet: this is the skiing, the mountain and the people, with offline pictures.

```
cargo test --release -p foreplay-powder -- --nocapture
cargo run --release -p foreplay-showcase --example ski_stills -- out.ppm forest 4.6 480 560 6
```

The scenes are `powder`, `moguls`, `groomed`, `fall`, `drop`, `bowl` and `forest`; `TRIP=1.3` throws the skier after 1.3 s. With 0 rays it prints what happens
instead; `PLAIN=1` leaves the clothes off a grey base layer, which is much quicker.

## How it works

- **Snow** is `foreplay_snow::cover`: tiles of 5 cm columns that exist only where somebody has been. A column
  is pressed until it is dense enough to carry the load. No kilogram is lost.
- **A skier** (`ski::Skier`) is one weight at the hips, legs with a limited reach, and two skis. Nothing is
  played back. `ski::Wish` says what they want: turn, brake, tuck, pop.
- **An edge** holds as much as the snow it cuts into can carry sideways. Past that the skis scrape, slow down
  and throw snow.
- **Moguls** (`slope::Moguls`): the hips follow a smoothed line over the bumps, and the legs bend and
  stretch to make up the difference. `Moguls::ride` skis them for characters.
- **The body** (`rider::Rider`) is Instinct's: `foreplay_motion::ski::Downhill` puts a whole person over those
  two skis, with a quiet head, loose arms and pole plants.
- **A flight** (`foreplay_motion::flight`) is taken from a filmed cliff drop, frame by frame: they see the edge
  coming and crouch, spring with their arms wide, fold, one arm high and one leg trailing, and reach for the
  snow. Short hops stay quiet.
- **A fall** (`rider::Rider::trip`, or by itself with `may_fall` when a landing is too hard) hands the body to `foreplay_motion::tumble::Tumble`: every part has its weight,
  the snow pushes back as hard as it can bear, and the bindings let go at what real ones are set to. When
  nothing moves any more and both skis are still on, `foreplay_motion::rise::Rise` gets them up: across the
  hill, a push off the uphill hand, and off again.
- **Powder** (`spray::Spray`) is what the skis threw, in lumps, crumbs and dust. Much of it together takes the
  air along, so a plume hangs and drifts where a single flake would stop.
- **The mountain** (`mountain::Mountain`) lays a winter over TerrainForge rock: it rounds what is small, fills
  hollows, leaves steep faces bare, finds a line down and plants a forest beside it.
- **The pilot** (`pilot::Pilot`) skis that line for characters, in linked turns, round the trunks.

## What it is held to

| | Skiers | Here |
| --- | --- | --- |
| Knees in moguls, change per turn | 50 to 60 degrees | 53 mean of 12 runs, 42 to 90 |
| Speed in moguls | 8 to 9 m/s | 6.4 to 8.8 m/s |
| Load in turns | 1.5 to 2 body weights in racing | 1.3 in easy turns of 3 s |

## What is still ours and not measured

- The strength of snow lighter than 180 kg/m3: fitted by eye so that a standing skier sinks to the knee.
- The size and spacing of the moguls: taken from our own xtricky, to be measured from film.
- How much a deep hole holds the legs.
- How long getting up takes, and by which way: no film we have shows it whole. A skier who has lost a ski
  stays down for now, and falls start only when the caller says so.
- Hits at the end of the legs' reach peak too high for an instant in some mogul runs (up to 14 body weights).
