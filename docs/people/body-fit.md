# Turn any body model into our sliders

```sh
python3 scripts/people/fit_body.py              # pick a file in a window
python3 scripts/people/fit_body.py body.glb     # or name it (drag it into the terminal)
```

Drop in an adult body model and get back a **body preset**: our own procedural body (sex, height,
mass and the 19 `BodyShape` sliders) matched to the model's shape, a side-by-side picture and a
closeness score. A few seconds on a laptop.

![Fit of two bodies: model grey, ours blue, outlines on top](body-fit.jpg)

*Left: an A-pose woman not made with our sliders (random scan body), 0.21 cm average tape
difference. Right: a T-pose man, 0.87 cm. Grey is the model, blue is our fitted body.*

## What you get (in `~/Foreplay Bodies`, or `--out`)
- `NAME.fpbody`: the preset, a dozen numbers in a text file. Nothing of the model is in it.
- `NAME-compare.png`: model and our body from the front and side, and both outlines on top of each other.
- `NAME-report.txt`: how the model was stood up, closeness, tape measures (model vs ours), every slider.

Use it in a game:

```rust
use foreplay_people::{Person, body_fit::BodyPreset};
let preset = BodyPreset::from_text(&std::fs::read_to_string("Coach.fpbody")?);
let person = Person::new(&preset.recipe(seed))?;   // face, skin and clothes from the seed
```

## Models it reads
OBJ, glTF, GLB, PLY and STL with plain Python (nothing to install). FBX, DAE, BLEND and USD through
Blender when it is installed (else export glTF first). Any units (m, cm, mm, inches), Y or Z up, any
facing, T-pose, A-pose or arms down, any mesh layout, welded or not.

Options: `--name`, `--sex woman|man|0..1` (default: the fit decides), `--height METRES` (when the
units are odd), `--fat 0.25` (sets the preset's mass, not its shape), `--yes`, `--no-open`.

Best results: one person, standing, in underwear or sportswear, hair off the shoulders. Clothes and
long hair count as body. Hands, feet, head and face are not fitted (faces have their own tools).

## Rules
- **Adults only.** The tool says so and asks before it runs; results stay inside our adult range.
- Use models you made yourself, CC0 models, or models you have permission to use.
- The model never leaves your computer: it is read by the script, handed to the fitter in a
  temporary file that is deleted afterwards, and no vertex, triangle or texture goes into the preset.
  Our body stays smooth: detail between the legs is never measured or copied.

## How it works (`crates/foreplay-people/src/body_fit.rs`)
1. **Stand it up** (`align`): up is the axis the skin spreads along most (area-weighted, so a T-pose
   as wide as it is tall still reads right), feet are the wider end, units are whichever of m/cm/mm/in
   gives an adult height, the torso's wide axis is left-right, and the toes say which way is front
   (the hips when there are no feet).
2. **Tape measure** (`Profile`): 48 horizontal slices from ankles to chin. In each: the summed girth
   (convex hull, as a tape reads) of every piece for the named tapes, the **torso girth** (the pieces
   that cross the middle line, so arms hanging beside the body cannot stand in for the chest or waist),
   the front and back on the middle line, and the side reach. The fit compares torso girth.
3. **Match the pose**: arm and leg angles are read off the model, and our body is posed the same.
4. **Fit**: sex and mass per height squared from a small grid, then Gauss-Newton with Levenberg
   damping over sex, mass and the 19 sliders (bodies built in parallel), Huber loss at 3 cm so one bad
   slice (a hand on a hip) can't pull the fit, and a small pull to 0 so sliders the tape can't see stay
   put. Sliders are held to +-3.

Checks: `cargo test --release -p foreplay-people body_fit -- --include-ignored` (Z-up centimetre
model facing X stands up right; known sliders found again from a scrambled A-pose triangle soup).
The report also gives the mean absolute difference in six height bands (`REGION_BANDS`), not only
one overall closeness number. Worked local checks are in [vicky-fit-check.md](vicky-fit-check.md)
and [mandy-fit-check.md](mandy-fit-check.md).

Gaps: muscle/flesh layers (`PersonRecipe.layers`) are fitted once they are on master; no head or
face fit yet; a sitting or strongly posed model needs a standing one. The tape is a convex-hull
profile only (it cannot see breast spacing/projection or other concavity), and a slice where the
arms join the torso, or the thighs join, is a topology step rather than a smooth shape error.
