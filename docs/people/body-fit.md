# Turn any body model into our sliders

```sh
python3 scripts/people/fit_body.py              # pick a file in a window
python3 scripts/people/fit_body.py body.glb     # or name it (drag it into the terminal)
```

Drop in an adult body model (or a whole folder of them) and get back a **body preset**: our own
procedural body (sex, height, the 20 scan shape components and the 19 `BodyShape` sliders) matched
to the model's shape, a side-by-side picture, a closeness score, anatomical measures and a report of
where our controls can't follow. A few seconds per body on a laptop.

```sh
python3 scripts/people/fit_body.py ~/Scans/      # a whole folder: presets + summary.csv + reach.md
```

![Fit of two bodies: model grey, ours blue, outlines on top](body-fit.jpg)

*Left: an A-pose woman not made with our sliders (random scan body), 0.21 cm average tape
difference. Right: a T-pose man, 0.87 cm. Grey is the model, blue is our fitted body.*

## What you get (in `~/Foreplay Bodies`, or `--out`)
- `NAME.fpbody`: the preset, a dozen numbers in a text file. Nothing of the model is in it.
- `NAME-compare.png`: model and our body from the front and side, and both outlines on top of each other.
- `NAME-report.txt` and `.json`: how the model was stood up, closeness, anatomical measures (model vs ours),
  the difference per body region, sliders that hit their limit, every slider.
- For several models: `summary.csv` (one row per body: every measure, gap and slider, ready for
  setting procedural targets and ranges) and `reach.md` (where our controls fall short, per body and
  on average; hand it to the body slider work).

Anatomical measures: height; bust and underbust girth; bust height; breast projection, spacing (peak
to peak), cleavage depth (peaks to the valley between them), upper breast slope and fold height;
waist, hip girth and hip width; buttock projection, buttock height and gluteal fold height; belly
depth; thigh and calf girth; shoulder width.

Use it in a game:

```rust
use foreplay_people::{Person, body_fit::BodyPreset};
let preset = BodyPreset::from_text(&std::fs::read_to_string("Coach.fpbody")?);
let person = preset.person(seed)?;   // face, skin and clothes from the seed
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
2. **Measure** (`Profile`): 64 horizontal slices from ankles to chin. In each: the girth (convex
   hull, as a tape reads) of every piece and of the torso, the torso's width, the side reach, and the
   front and back outline in 7 columns across the body (middle line, each breast's inner slope, peak
   and outer side; each buttock the same way).
3. **Match the pose**: arm and leg angles are read off the model, and our body is posed the same.
4. **Fit**: the best plain scan body over sex and a build range from BMI 13.5 to 52 (about 90 to
   300 lb at average heights), then Gauss-Newton with Levenberg damping over the 20 scan shape
   components and the 19 sliders (bodies built in parallel), Huber loss at 3 cm so one bad slice (a
   hand on a hip) can't pull the fit, and a small pull to 0 so shapes the tape can't see stay put.
   Sliders are held to +-4, scan components to +-6.

Our own extreme bodies, fitted (average difference, cm): 45 kg / 1.78 m woman 0.19, 120 kg / 1.62 m
woman 0.79, 135 kg / 1.75 m man 0.26, full-busted woman 0.24, lean man 0.28.

Checks: `cargo test --release -p foreplay-people body_fit -- --include-ignored` (Z-up centimetre
model facing X stands up right; a scrambled A-pose triangle soup of a known body is followed within
0.4 cm and its preset rebuilds the same body).

Gaps: muscle/flesh layers (`PersonRecipe.layers`) are fitted once they are on master; no head or
face fit yet; a sitting or strongly posed model needs a standing one; arms resting against the chest
can shift the bust tape by about 2 cm.

Current reference baseline: [body-baseline.md](body-baseline.md) — six clean nude reference fits
(Vicky, Mandy, Nicole, Jason, James, Halloween) with the current outline-band fitter and scan-bearing
presets in [`presets/`](presets/). Worked historical checks: [vicky-fit-check.md](vicky-fit-check.md)
and [mandy-fit-check.md](mandy-fit-check.md); those were recorded on the earlier torso-girth fit
base, and their tables are historical evidence, not current fitter output (their presets have been
replaced with the scan-bearing fits). Illustrated reference-body measurements and fit check:
[reference-body-measurements.html](reference-body-measurements.html).
