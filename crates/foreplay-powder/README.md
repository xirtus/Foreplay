# Powder

A mountain where the snow has weight, depth and a memory, and everybody on it skis because of what the snow
does to them. This is the first part: the skis. There is no picture yet.

```
cargo test --release -p foreplay-powder -- --nocapture
```

## How it works

- **Snow** is `foreplay_snow::cover`: tiles of 5 cm columns that exist only where somebody has been. A column
  is pressed until it is dense enough to carry the load. No kilogram is lost.
- **A skier** (`ski::Skier`) is one weight at the hips, legs with a limited reach, and two skis. Nothing is
  played back. `ski::Wish` says what they want: turn, brake, tuck, pop.
- **An edge** holds as much as the snow it cuts into can carry sideways. Past that the skis scrape, slow down
  and throw snow.
- **Moguls** (`slope::Moguls`): the hips follow a smoothed line over the bumps, and the legs bend and
  stretch to make up the difference. `Moguls::ride` skis them for characters.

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
- Hits at the end of the legs' reach peak too high for an instant in some mogul runs (up to 14 body weights).
