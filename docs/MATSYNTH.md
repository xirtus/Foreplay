# Matsynth: materials grown from math

`crates/foreplay-matsynth` (MPL-2.0) grows photoreal PBR materials by simulating how a surface
forms, instead of shipping photo scans: like PMS fakes an instrument by simulating the string
and body, Matsynth fakes a Poly Haven scan by simulating the bark, soil or rock. It bakes the
layers a scan ships (albedo, OpenGL normal, roughness, height) with Poly Haven file names, so an
engine swaps a scan for a grown map by path.

Full report with side-by-sides, scores and the method: `docs/reports/matsynth/index.html`.

## Materials

| name | grows | reference scan (CC0) |
|---|---|---|
| `bark` | splits from girth-growth strain, furrows that interlace, fibre strips | `bark_willow` |
| `forest_floor` | soil bed, leaves/straw/twigs deposited with a z-buffer and rotting, grass tufts | `forrest_ground_01` |
| `rock_face` | joint families with T-junctions, blocks, fracture facets (Hurst 0.8), rounding, stains, chips | `rock_face_04` |
| `mud_leaves` | mud bed, rotting leaves, clover rosettes colonising in patches | `brown_mud_leaves_01` |

## Run

```sh
cargo run --release -p foreplay-matsynth -- gen --out out/ [--size 2048] [--seed 7]
cargo run --release -p foreplay-matsynth -- ab --refs DIR --out ab/ [--fit]
FLORA_MATERIALS=matsynth cargo run --release -p foreplay-flora --bin flora_forest -- --capture shots --views floor,glade --msaa 1
```

`ab` needs the scans' `<name>_{diff,nor_gl,rough}_1k.jpg` in DIR (Poly Haven, CC0). It writes
`ab_<material>.png` sheets (rows: lit by the same sun, albedo, normal; left scan, right synth) and
`ab.md` (colour, brightness and slope spectra per octave, tilt, grain). `--fit` refits the tone
curves in `crates/foreplay-matsynth/fits/` (37 numbers per material); shape is never fitted by
painting, only by changing the sim.

## Rules for improving it

1. Name the physical process first, in the module doc.
2. Change the simulation, never paint the output.
3. Measure component colours from the scan (k-means), not by eye.
4. Every change goes through `ab`: the lit row first, then the bands that disagree. Paste the
   new `ab.md` rows in the PR.
5. Keep materials tileable (`tests/grow.rs` checks seams) and deterministic per seed.
