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

- Bike trails show the same prints as camel paths, not tire tracks.
- The storm does not yet take `foreplay_ground::Air` as a push, nor does cloth: both use one wind.
- Cloak and head cloth are simulated once for a pose, then only flutter in the shader. There is no
  contact between the cloak and the legs of a walk that goes on.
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
