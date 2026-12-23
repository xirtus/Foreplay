# Dunes and dust storms (`foreplay_sand::dunes`)

Dry sand in the wind, from single ripples to a sea of dunes, and the storm that comes over it.

| Part | What it does |
|---|---|
| `Dunes` | A closed square of rock with sand on it. The wind's push over the dunes (after Jackson and Hunt, solved with our own FFT), a sheltered pocket of still air behind each crest, sand carried and dropped with a saturation length, and slides at 33 degrees. Sand is moved, never made. |
| `Sea` | A sand sea with no flat ground: winds that take turns build one great star dune with arms and smaller dunes everywhere. |
| `Edge`, `Tread` | A brink from close by, on a 5 cm grid: the flanks run on until they meet in a true edge, and feet press it down, push sand aside and set off small slides. |
| `Ripples` | Hopping and creeping grains (after Nishimori and Ouchi) grow a repeating patch of wind ripples. |
| `render::Sky` | Colours of a clear or dusty sky for any height of the sun. |
| `render::StormSpec` | The storm on the graphics card: dust makes air heavy, heavy air runs along the ground and lifts more dust. 176 x 44 x 112 cells of 8 m, repeating sideways. |
| `render::Desert` | Draws it: rings of ground meshes with real ripples, sand streaming over crests, tents and people with moving cloth, the storm lit through its own dust. |

A second, finer `Dunes` (0.19 m cells) lies round the camp. Tents stand in it as rock, so drifts
grow behind them and the wind digs beside them.

```
cargo run --release -p foreplay-sand --features app --example dune_sea -- --view all --size 1920x1080 --samples 2 --out out
cargo run --release -p foreplay-sand --features app --example dune_sea -- --film storm --out film   # grow, crest, storm, after
```

Views: `edge erg caravan jump path top sea map crest ripples camp people near wall inside after`. The
first run lets the wind blow for about 3 years (half a minute) and keeps the result in the temporary
folder.

The paths come from TerrainForge (`landform::carve_with_routes`): camel paths, bike trails with jumps
and tracks. Sand that is steep slides back over them. A path is `slid` below 0, where the renderer
draws prints instead of ripples. The camels are `foreplay_polyamour::dromedary`, cloak and head cloth
`foreplay_persona::robe`: both sheets fall on the posed body and lean with the wind.

## Known gaps

- Bike trails in the dune pictures show the same prints as camel paths. Tyre tracks exist on Causeway's trails.
- The storm does not yet take `foreplay_ground::Air` as a push, nor does cloth: both use one wind.
- In the still pictures and films cloak and head cloth are simulated once for a pose, then flutter in the
  shader. In the live games they are simulated all the time (`foreplay_persona::robe::puppet`).
- The field repeats every kilometre. Heights vary far off, but the eye can find the great dune again.
- Times on a real graphics card are not measured. In software (4 cores) a 1600 x 1100 picture with
  9 samples a pixel takes 7 to 10 s, one storm step of half a second about 1 s.

## Sand that gives way (`dunes/soft.rs`)

`Dunes::bed(x, z)` says how loose the sand lies and how deep. It reads the solver: grain fall in the still
pocket behind a crest and fresh slides are loose, wind-packed flanks and trodden paths are firm, and firm backs
run through every loose bed, so there is always a way. The firm rims move with the dunes.

- `Bed::sinks(load, area)`, `bears(down, area)` and `grips(down, area)`: depth, push and pull-out force of one
  foot, for a walk that works out its own balance (person, camel). Push grows with depth and area.
- `Wader`: a whole walker without joints. Who keeps going sinks to the shin, who stops goes to the hips.
- `Dunes::part`: a body wading through a fine grid pushes a collar ahead and leaves a furrow that runs in.
- `Dunes::rub_out`: wind wears tracks away. `Dunes::steady_round`: the ground near a walker changes slowly
  while the hills further off keep wandering at full pace.

The stiffness values (1.6 MPa/m packed, 0.02 MPa/m loosest) are chosen to give 2 cm and hip depth for 75 kg;
they are not measured from a sample.

## Live games (`dunes/live`)

`Sandways` walks over the moving dunes, `Race` rides camels round them. The dunes turn in a `Mill` of their
own (a worker in the browser) and the picture glides from one state to the next.

| Part | What it does |
|---|---|
| `burial::Burial` | A storm throws the walker down and covers them. A steady beat of pushes lifts the heap; its crust breaks into plates that fit together, tilt, burst and crumble. Poses: `foreplay_motion::buried`. |
| `wall::Wall` | A dune that rises across the way, lets someone through a gap that wanders and shuts, then runs out. What lay under it comes back when it is gone. |
| `tempest::Tempest` | A camp and a tornado in one `foreplay_ground::Air`. People lean, run, are carried off, land, and climb out of the sand. `Mill::scour` digs its trench and keeps every grain. |
| `tent::Tent` | Woven cloth on poles, ropes and stakes. The pull in every link is known in newtons: stakes come out at 0.9 to 1.8 kN, seams open at 0.65 to 2.2 kN, then the rest flies and is slowly covered. |
| `mire::Quagmire` | Quicksand round a spring, and a dry pit. A camel sits in it to the belly; the player crosses on planks, ties the rope, digs and gets it out, or goes in and floats out. |
| `quick::Mired`, `quick::Block`, `quick::Plunge` | A body, a load and a stone in quicksand, see below. Poses: `foreplay_motion::mired`. |
| `soak::Soak`, `soak::Skin` | Where the ground is wet and quick, and its surface: dents that run in, furrows, ripples in the mud. |
| `grit::Grit` | Loose grains and clods in the air: splashes, and the jet out of dry sand. |

```
cargo run --release -p foreplay-sand --features app,live --example sandways -- pack sandways.bin
cargo run --release -p foreplay-sand --features app,live --example sandways -- play sandways.bin out 40 60 1200x675 0 camp
sh crates/foreplay-sand/web/build.sh out        # the page with all four games
```

One step of the walk costs about 6 ms of one processor core at 60 steps a second, nearly all of it the
walker's own cloak; the camp with four people, four tents and the wind adds 5 ms (measured natively; a
browser is slower). The quicksand costs about 14 ms a step
at 60 steps a second, most of it cloth and the surface near the player. The rope and seam strengths are sensible guesses, not measured from real tents.

### Quicksand

Two kinds, because they behave in opposite ways.

- **Wet** (sand, clay and salt water): stands like firm ground until it is shaken, then turns thin, and packs again
  below. It is about twice as heavy as a person, so nobody goes under by themselves: a body floats at the
  waist or chest. What holds people is the packed sand round the legs, which has to be loosened slowly.
  Thrashing thins the sand and tires; lying back spreads the weight and lets the legs come up; the rope pulls
  with real newtons against that hold. After Khaldoun, Eiser, Wegdam and Bonn, *Liquefaction of
  quicksand under stress*, Nature 437 (2005).
- **Dry** (sand so loosely packed that air holds it up): a stone drops through it almost unhindered, the hole
  falls in behind it, and the closing walls throw a thin jet of sand high into the air. After Lohse, Rauhe,
  Bergmann and van der Meer, *Creating a dry variety of quicksand*, Nature 432 (2004).

How fast it thins, sets and grips are values of ours, chosen so that these findings come out. The pool mirrors sky and
dunes, not people or animals.

```
cargo run --release -p foreplay-sand --features app,live --example quicksand -- pack quicksand.bin
cargo run --release -p foreplay-sand --features app,live --example quicksand -- play sandways.bin race.bin quicksand.bin out 72 60 960x540 0 alone
```
