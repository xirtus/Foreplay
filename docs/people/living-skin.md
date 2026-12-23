# Living skin

Skin that slides over muscle and bone, folds where it is squeezed, and shows what the body is going
through. Works on every `foreplay-people` person; the crate under it (`foreplay-skin`, MPL-2.0, no
dependencies) works on any mesh.

```rust
use foreplay_people::{LivingSkin, Motion, Person};
use foreplay_skin::{Drive, Surroundings};

let hero = Person::random(3)?;
let mut skin = LivingSkin::new(&hero);           // once, at load
// each frame
skin.vitals.step(dt, &Drive::run(3.5), &Surroundings::at(26.0));
let body = hero.animate(Motion::Run, phase)?;    // later: the soft body's output
let positions = skin.settle(&body);              // draw these
let look = skin.look();                          // flush, water, goosebumps, veins per vertex
```

![Effort](living-skin-effort.jpg)
![Sliding](living-skin-slide.jpg)
![Dials](living-skin-dials.jpg)
![Close up](living-skin-closeups.jpg)

## The body: `Vitals`
Tell it what the person does (`Drive::run(speed)`, `Drive::work(amount)`, `fear`, `embarrassment`) and
what is around them (`Surroundings`: air, humidity, wind, rain, clothes). It keeps heart rate, breathing,
oxygen debt, core and skin temperature for 17 regions, sweat, and shivering.

- Heat: Gagge's two-node model with one skin node per region. Sweat by region: Smith and Havenith 2011.
  Shivering: Tikuisis and Giesbrecht 1999. Oxygen cost of walking and running: ACSM equations.
- Oxygen debt is why people pant after a sprint is over.
- Overheating slows anyone down: past about 39 C the body stops giving what is asked.
- `vitals.motion()` gives breath, tremor, muscle pump and panting to whatever moves the body.
- Flush, goosebump and vein thresholds are our estimates, not measurements.

`cargo run --release -p foreplay-skin --example vitals_log` prints a run, a sprint, the recovery and the cold.

## The skin: `SkinSlide`, `Wrinkles`
Every skin vertex is a point walking over the posed body's surface, pulled by its neighbours and tied
loosely to its home spot. Looseness is per region (elbows, belly and back are loose; palms, soles and
faces are tied down). Squeezed skin keeps its length, so it folds: height follows from the length it has
to hide, neighbours share phases so folds run unbroken, and last frame's phases carry over so folds
deepen in place. Skin is at ease in everyday poses, not in the T-pose, so standing people stay smooth.

Order each frame: pose, soft body (fat, muscle, breathing), then skin.

## Dials: `SkinControls`
`slide`, `wrinkles`, `flush`, `sweat`, `veins`, `goosebumps`: 1 is true to life, 0 is off, 2 is a
stylised hero. `set_age` loosens the skin.

## Costs
About 10 ms a frame for one person on one CPU core of the build container (18,439 vertices), so use it
for heroes, not crowds. `Vitals` alone costs almost nothing and suits everybody.

## Known gaps
- The CPU studio (`persona_living_skin` example) draws all of it. The game's GPU skin shader takes only
  pulse, sweat and blush so far (`PhysiologicalSkinState::from_vitals`).
- Sweat beads stand still; they do not run down the skin yet.
- `skin_veins` paths are drawn by hand; the anatomy work's vessels will replace them.
- Breathing and shivering in the example films are simple stand-ins for the soft body.
- Very deep bends cut the body mesh into itself (behind the knee), and skin cannot repair that.
