# Jiggle

Fat and slack muscle are a soft layer on the bones. `foreplay_people::Jiggle` moves that layer over
the whole skin of any `Person`: it lags when the body speeds up, swings when it stops, sags when the
body tilts, and settles.

```rust
let mut jiggle = Jiggle::new(&person)?;            // once per person, 0.1 to 0.5 s
// every frame:
let mats = person.bone_matrices(&pose)?;
let skin = person.skin(&mats);                     // plus MuscleRig::bulge offsets, if used
let drive = JiggleDrive { tension: Some(&bulge.tension), motion: living.vitals.motion() };
let body = jiggle.step(&mats, &skin, &drive, dt);  // then LivingSkin::settle(body)
```

- **How thick**: the fat under each vertex comes from the person, by comparing them with a lean copy
  of themselves, and adds up to four fifths of their fat. `Jiggle::fat()` gives it in metres.
- **How fast**: thickness sets the swing. At the navel a 55 kg man sways at 16 Hz, too stiff to see,
  a 136 kg man at 4 Hz and a 136 kg woman at 3 Hz. `Jiggle::frequency(vertex)`.
- **How far** (running, navel): 2 to 3 mm at 55 kg, 2 to 3 cm at 136 kg.
- **Tensed muscle** holds still; pass `tension` from `MuscleRig`. **Tight clothes** hold flesh too:
  `jiggle.wear(&cover, 1.0)`.
- **Breathing** lifts the ribs and belly from `Vitals::motion()`; `breathe` puts it on the pose.
- **Dials**: `controls.amount`, `controls.firmness`, `controls.breath`.
- It ticks at 240 Hz inside, so 30, 60 and 120 frames per second agree to about a millimetre. Jumps
  over 60 m/s count as a cut and start settled; call `reset()` for your own cuts.
- **Cost**: 2 to 3 ms a frame for one person on one CPU core. Use it for the people near the camera.

Stiffness, damping and the ordinary fat and muscle map are marked `GUESS` in `jiggle.rs`: they sit
inside published ranges and are not measured on one person.

Not yet: flesh pressing against flesh, chairs or the ground.

Film it, without on the left and with on the right:

```
cargo run --release -p foreplay-persona --example persona_jiggle -- OUT run:move=run,kg=84,seed=3,hair=60000
```
