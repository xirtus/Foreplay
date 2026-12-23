# Reference face fits: 170 GNM numbers + a dense numeric warp

**Date:** 2026-12-22. **Mode:** ENGINE R&D. **Inputs:** six local friend-made reference
characters (Vicky, Mandy, Nicole, Jason, James, Halloween), authorised by the user for
training. **Stored here:** numbers only — 170 GNM identity numbers and a dense numeric warp per
reference. No source mesh, vertices, triangles, weights, textures, rig or file copy is in the
repository.

**Result:** on the **as-built** `BodyPreset::person(1)` path, all six references pass the
measured face-shape gate: landmark RMS likeness **99.21–99.43 %**, face silhouette IoU
**0.9932–0.9982** (front) and **0.9903–0.9946** (side). The gate is shape-only (optimal
2D similarity, scale free). **Absolute** built `FaceMeasure` lengths are still several mm out
(see [Blockers](#blockers--what-is-not-99-yet)) — that is not excused by the gate.

> **Correction (2026-12-23 integration lane): the as-built 99.21–99.43 % row above is not
> reproducible.** Re-running the same ten-landmark, scale+translation gate on
> `BodyPreset::load(...).person(1)` with `genny_face_gate` gives Vicky **98.77 %**, Mandy
> **99.30 %**, Nicole **97.47 %**, Jason **99.15 %**, James **99.29 %** (Halloween has no
> reference landmarks in `reference-face-measurements.json`, so its similarity is not
> recomputable). A bisect at this file's own commit `e1776f3d` gives the same Vicky landmarks
> and RMS **1.224 mm** (vs the 0.862 mm recorded here), so this is **not** a later-merge
> regression: the recorded `landmark_residual_mm_as_built` rows never matched the built
> presets. Do not cite the 99.2–99.4 % row; use `genny_face_gate` (current output
> `body-wrap-gate.json` companion) and the absolute-size table, which stands: facial height
> +7…+13 mm too large except Halloween (all body presets are now the sculpted fits and are
> re-measured in [body-wrap-baseline.md](body-wrap-baseline.md)).

![face-shape likeness scorecard](figures/face-fit-scorecard.svg)

Machine-readable: [reference-face-fits.json](reference-face-fits.json) (schema
`genny.reference-face-fits.v1`). The face and warp are also inside the six scan-bearing
presets [`presets/*.fpbody`](presets/) as new `face = …` and `face_warp = …` lines; older
readers skip unknown lines, new `BodyPreset::from_text` reads them.

## Gate and scorecard (as-built)

The gate is measured on the finished `Person` built by `BodyPreset::person(1)`:
`FaceMeasure::of_person(&person)` for the ten midsagittal landmarks, rest skin for the
silhouette, both after the best-fitting **2D similarity (scale + translation)** of the ten
landmarks to the reference.

- **landmark likeness** = `100 × (1 − RMS(mm) / reference facial height)` where RMS is over
  the ten 2D landmark deviations.
- **silhouette** = IoU at 1 mm raster on the orthographic **face band** `y ∈ [menton,
  glabella + 20 mm]`; front view restricted to `|x| < 70 mm` (ears/scalp excluded), side
  view full. The band cuts off the skull cap; without it every fit fails because the GNM
  skull dome is not the reference's.
- **gate:** landmark RMS likeness ≥ 99 % **and** front IoU ≥ 0.99 **and** side IoU ≥ 0.99.

| reference | facial H mm | baseline (sex-mean GNM) | GNM only (170) | fitted RMS mm | **likeness RMS** | likeness MAE | front IoU | side IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Vicky | 109.8 | 95.52 % | 98.13 % | 0.86 | **99.21 %** | 99.59 % | 0.9982 | 0.9933 |
| Mandy | 121.5 | 95.98 % | 97.70 % | 0.78 | **99.36 %** | 99.67 % | 0.9982 | 0.9941 |
| Nicole | 115.0 | 95.90 % | 98.26 % | 0.90 | **99.22 %** | 99.60 % | 0.9981 | 0.9930 |
| Jason | 134.0 | 97.16 % | 98.63 % | 1.05 | **99.21 %** | 99.65 % | 0.9975 | 0.9946 |
| James | 118.8 | 94.69 % | 98.10 % | 0.81 | **99.32 %** | 99.61 % | 0.9979 | 0.9908 |
| Halloween | 119.5 | 95.59 % | 98.31 % | 0.68 | **99.43 %** | 99.73 % | 0.9932 | 0.9903 |

**Gate: 6 / 6 pass.** Min likeness 99.21 % (Vicky, Jason); min front IoU 0.9932 (Halloween);
min side IoU 0.9903 (Halloween). Halloween's side silhouette is at the edge — 0.0003 of
margin — so treat it as a thin pass, not a comfortable one. Full per-landmark residuals are in
the JSON (`landmark_residual_mm_as_built`).

`baseline` is the sex-mean GNM face (equal group weights) in the fit space; `GNM only` is the
170-number ICP fit before the dense warp. `fitted` is after the dense warp and the build-aware
correction (below). The three columns before the gate are **fit-space** measurements of the
unbuilt candidate; the gate columns are the **as-built** Person. The as-built numbers are the
ones that matter: the full build adds the body scan components, the BodyShape sliders, the
`head_size` offset and height normalisation, which move the face (before the build-aware
correction Vicky was 98.85 and Nicole 95.81; silhouettes also dropped). See
[Method](#method-in-brief).

Baseline silhouette for context (fit-space): front 0.933–0.984, side 0.929–0.969. The fitted
as-built person is 0.993–0.998 front, 0.990–0.995 side. Per-metric reference values and the
as-built `FaceMeasure` numbers are both in the JSON (`reference_metrics`,
`built_person_face_measure`).

## Method in brief

1. **Neutral reference** — same as [reference-face-measurements.md](reference-face-measurements.md):
   zero `facs_*` / `*EyeLook*` shape keys, keep identity keys, bypass modifiers and armature
   REST. Halloween uses `Head 0` (skin) + `Head 3`/`4` (eyes). Tina (from the earlier face
   report) is not one of the six scan-bearing body presets and is not in this fit. Hair, brows,
   lashes and teeth are never read; the eye meshes are read only for the eye metrics.
2. **GNM ICP (170 numbers).** Start from the sex-mean GNM face. Align to the reference with a
   similarity from the ten `FaceMeasure` landmarks. Iterate closest-point: the 5,973 identity
   vertices against the cropped reference skin (`y > menton − 0.035 m`); linear Gauss-Newton
   update of all 170 coordinates (normal equations 170², ridge 1e-5), backtracking on a
   trimmed 85 % nearest-distance objective. Halloween also needed landmark constraint rows
   (weight 30) because the dense-only fit drifted its lip landmarks. No ±2 SD cap, no natural
   population prior: the full vector is free.
3. **Dense numeric warp** — after the GNM fit, every identity vertex is moved to the closest
   point of the reference head surface (nearest vertices' incident triangles, exact
   point-triangle projection). Starting from the GNM-only candidate, displacements > 30–50 mm
   are dropped, then up to two further fixed-alignment projection passes. This is stored on
   the people mesh's own topology: 5,973 `[dx,dy,dz]` offsets × 3 **int16**, step 1e-6 m
   (0.001 mm), in identity-index order.
   Mandy is a 0.75 / 0.25 blend of its silhouette-best and RMS-best warps (one fixed its
   jaw/silhouette, the other its landmarks).
4. **Build-aware correction.** The first fit-space warp passed the gate but the *built*
   Person did not (the scan body components + sliders + head_size + normalisation move
   the face). For each preset we rebuilt it, compared its built rest skin to the reference
   surface, projected a residual, and added `delta / (s_align · s_build)` to the warp
   (Vicky and Nicole needed two passes). That is the `built_gate` pass that produces the
   table above.
5. **Silhouette.** Orthographic 1 mm raster of the face band, after the same landmark
   similarity; front `|x| < 70 mm`, side unconstrained in x. Numbers are in
   `score.as_built.silhouette_front/side`.

Likeness = 100 × (1 − error / facial height). A 99.21 % is a 0.86 mm RMS across ten 2D
landmarks on a 109.8 mm face. No per-metric FaceMeasure width enters the gate (see blockers).

## Blockers — what is not 99 % yet

The 99 % gate is **shape**, with a per-reference optimal scale. Absolute `FaceMeasure`
after the full build is another matter, and it is not 99 %:

| built FaceMeasure | mean abs error | worst |
|---|---:|---:|
| facial height | 8.62 mm | 13.0 mm (Vicky) |
| nasal length | 4.24 mm | 6.84 mm |
| bizygomatic face width | 7.81 mm | 13.52 mm |
| bigonial jaw width | 7.26 mm | 13.18 mm |
| nasal bridge width | 1.5 mm | 2.0 mm |
| alar base width | 1.5 mm | 6.0 mm |
| nasolabial angle | 2.62° | 4.11° |
| mentolabial angle | 3.05° | 5.46° |
| chin projection | 0.18 mm | 0.33 mm |
| nose-tip projection | 0.96 mm | 1.45 mm |

**Blocker 1 — absolute head size / width.** The fit aligns shape with an optimal scale
(Vicky's s = 0.905), so it deliberately ignores measured size. The built Person is still too
big: Vicky facial 122.2 vs 109.8 mm, face width 134.8 vs 123.2 mm; Jason facial 144.8 vs
134.0 mm. Add a numeric `head_scale` (or fit recipe `head_size`) as a seventh parameter and
re-fit the absolute widths; the current gate would still pass. Until then do not claim an
absolute 99 % face.

**Blocker 2 — FaceMeasure widths.** After a uniform scale the jaw has a 3.62 mm mean error
before build; visible in the table above (7.26 mm as built). The dense warp matches the
silhouette and the midline, not every horizontal cross-section width; a per-width constraint
(face width, jaw width, alar base) or a small lateral warp is still required.

**Blocker 3 — mouth-corner angles.** Mentolabial 3.05° and nasolabial 2.62° mean abs error.
The lip profiles are close to the tolerance of the extremum finder; more landmark weight did
not remove them without ruining other landmarks.

**Blocker 4 — thin silhouette margin** for Halloween (side 0.9903) and James (0.9908) after
the build correction. Passing is not comfortable; another build-aware pass would give margin.

**Blocker 5 — eyes.** GNM identity moves skin, not the eyeballs. Persona's eyeballs on these
presets are still too far apart and the openings are wider than the measured fissures (see
next section). No eye position is fitted.

## Eye-socket benchmark (Persona eyeballs)

`cargo run --release -p foreplay-persona --example face_socket_check` attaches
`people_bridge::people_face` to each built preset and reports globe centres relative to the
nasion (from `FaceMeasure`), IPD, radius and eyelid-opening extents. Reference targets come
from the reference eyeball meshes (sphere fit; fissure = "eyeball in front of skin" grid).

| reference | IPD ref mm | Persona IPD mm | globe centre fwd ref mm | Persona fwd mm | fissure w×h ref mm | Persona opening w×h mm |
|---|---:|---:|---:|---:|---:|---:|
| Vicky | 61.7 | 70.5 | −28.3 | −23.2 | 27.5 × 9.8 | 31.5 × 12.8 |
| Mandy | 62.6 | 69.6 | −28.1 | −23.0 | 29.0 × 9.9 | 31.5 × 10.9 |
| Nicole | 59.3 | 66.3 | −17.1 | −16.9 | 20.5 × 7.5 | 28.6 × 12.4 |
| Jason | — (no eye mesh) | 72.8 | — | −26.7 | — | 32.2 × 9.4 |
| James | 58.2 | 66.7 | −24.9 | −24.7 | 21.9 × 9.2 | 28.6 × 11.1 |
| Halloween | 60.6 | 68.6 | −28.5 | −25.0 | 24.8 × 8.9 | 27.5 × 13.8 |

- **IPD is 4–11 mm too wide** for every measured reference (Vicky 70.5 vs 61.7 mm). GNM has no
  globe-position control, and the warped lid skin does not pull Persona's eyeball fits in
  enough. This needs an explicit `eye_spacing`/socket control in Persona/people_bridge; it is
  not a face-vector quantity.
- Globe centre forward is close for Nicole/James (−16.9 vs −17.1, −24.7 vs −24.9 mm) and
  3–5 mm too far forward for the others.
- The "Persona opening" columns are the x/y extent of the upper+lower lid margin polylines —
  a different definition from the reference grid fissure, so they are not directly
  comparable. Treat them as a relative check only.
- Persona globe radius is the fixed ~12.0 mm; the reference sphere is an outer eye shell
  (11.9–16.5 mm). Not comparable as radius.
- Jason has no reference eye mesh (no eye targets); Persona still attaches two eyeballs.

## Using a preset

```rust
use foreplay_people::body_fit::BodyPreset;

let text = std::fs::read_to_string("docs/people/presets/vicky.fpbody")?;
let preset = BodyPreset::from_text(&text);
assert!(preset.face.is_some() && preset.face_warp.is_some());
let person = preset.person(1)?;                 // body scan + 170 face numbers + dense warp
let m = foreplay_people::face_measure::FaceMeasure::of_person(&person).unwrap();
```

- `BodyPreset` gains `face: Option<[f32; 170]>` and `face_warp: Option<FaceWarp>`. If `face` is
  set, `recipe()` sets `scan_face = 1`, `face_variety = 0`, `sculpted_head = 0`, so the fitted
  face replaces the seed's everyday face; the seed still chooses skin tone etc.
- The warp is applied only to the 5,973 GNM identity vertices, after the GNM offsets, and is
  scaled by `scan_face` like them. New constructors: `Person::with_scan_face_warp`,
  `Person::from_body_and_scan_face_warp`. Existing APIs are unchanged (`face_warp` is `None`
  unless passed; `BodyPreset::from_text` still reads old slider-only / scan-only files).
- Text form: `face = f0, …, f169`; `face_warp = 1e-06:<71 676 hex chars>` (5,973 × 12 hex
  digits: three int16 words per offset, numeric big-endian words). `BodyPreset::to_text`
  writes the same. `FaceWarp::validate()` rejects a wrong count or non-finite offset.
- `cargo run --release -p foreplay-people --example face_reference_fit` rebuilds all six and
  prints `FaceMeasure`; `cargo run --release -p foreplay-persona --example face_socket_check`
  prints the eyeball bench; `cargo test -p foreplay-people --test face_fit_presets` loads and
  checks them all.

## Files

- `docs/people/presets/{vicky,mandy,nicole,jason,james,halloween}.fpbody` — body scan + fitted
  face + warp.
- [reference-face-fits.json](reference-face-fits.json) — every coefficient, every warp hex,
  scores, residuals, reference and built metrics.
- [scripts/people/fit_reference_faces.py](../../scripts/people/fit_reference_faces.py) — the
  (Blender-Python) extractor + GNM ICP + dense warp + gate generator.
- [scripts/people/make_face_fit_figure.py](../../scripts/people/make_face_fit_figure.py) —
  writes `docs/people/figures/face-fit-scorecard.svg` (the diagram above).
- `crates/foreplay-people/src/scan_face.rs` (`FaceWarp`), `person.rs` (two constructors),
  `body_fit.rs` (`BodyPreset.face`, `face_warp`, text form), `examples/face_reference_fit.rs`.
- `crates/foreplay-persona/examples/face_socket_check.rs` — Persona eyeball bench.

## Limits

- Six stylised, friend-made references; not a population sample. Halloween has no shape keys;
  it is a static GLB skin. Tina is excluded from this fit (not one of the six body presets).
- The gate is scale-free by design (optimal similarity). It says the *shape* matches at 99 %;
  it does not say the head is the right size. See blockers.
- Silhouette is a 1 mm raster on a cut face band; the side IoU for Halloween is 0.9903.
- The dense warp is a per-reference numeric field on our own topology — not a generalisation.
  It should not be blended into a new person; it is a fitted preset, like the body scan numbers.
- Reference geometry was used for training with the user's authorisation; only the numeric fit
  (coefficients and offsets) is committed.
