# foreplay-people: realistic people in one call

Any game gets varied, realistic, rigged adults with faces in a few lines:

```rust
use foreplay_people::{Expression, Motion, Person, PersonRecipe};

let crowd = Person::crowd(12, 7)?;                       // 12 different everyday adults
let mut hero = Person::new(&PersonRecipe::woman(42, 1.68, 61.0))?;
hero.set_face(&Expression::Smile.muscles());             // or any FaceMuscles mix
let skin = hero.animate(Motion::Walk, t)?;               // Idle / Walk / Run / any PoseSpec
let mesh = hero.mesh(&skin);                             // positions, normals, uvs, indices
```

Proof sheet: `cargo run --release -p foreplay-people --example people_showcase -- OUT_DIR 10 7`
(CPU only: a crowd idle and walking, and two faces through all expressions).

## Body builds
`cargo run --release -p foreplay-persona --example persona_body_sheet -- OUT_DIR a:build=Statue b:sex=0,waist=-2,hips=1`

![Women](bodies-builds-women.jpg)
![Men](bodies-builds-men.jpg)

Reference body measurements (breast/nipple-proxy, buttock, normalized outlines), aggregate ranges and the
Vicky/Mandy fit checks: [reference-form-measurements.md](reference-form-measurements.md) — or the
[illustrated page](reference-body-measurements.html).

Generated body views — actual headless CPU renders of the six current scan-bearing presets
(Vicky, Mandy, Nicole, Jason, James, Halloween) as generated `Person` bodies (full body, chest,
pelvis and rear): [reference-body-views.html](reference-body-views.html). Current-fitter baseline
and silhouette IoUs: [body-baseline.md](body-baseline.md).
`bash scripts/people/render_body_views.sh` rebuilds the 48 PNGs, the gallery and its Quick Look snapshot.

**Current handoff (round 14, 2026-12-23):** the composed candidate now has the
global affine rest-space bind, depth-composition gate (0 competing px), and
22/22 vulva mesh gates with no pending; visual acceptance is still NO-GO, in
[genny-anatomy-round-14-handoff.md](genny-anatomy-round-14-handoff.md). Earlier
chapters: [round 13](genny-anatomy-round-13-handoff.md),
[round 12](genny-anatomy-round-12-handoff.md),
[round 11](genny-anatomy-round-11-handoff.md),
[round 10](genny-anatomy-round-10-handoff.md),
[round 9](genny-anatomy-round-9-handoff.md),
[round 8](genny-anatomy-round-8-handoff.md),
[round 7](genny-anatomy-round-7-handoff.md),
[round 6](genny-anatomy-round-6-handoff.md),
[round 5](genny-anatomy-round-5-handoff.md),
[round 4](genny-anatomy-round-4-handoff.md),
[round 3](genny-anatomy-round-3-handoff.md),
[round 2](genny-anatomy-round-2-handoff.md),
[round 1](genny-fidelity-handoff.md).

People in these pictures come with their own skin, eyes, brows and hair; `grid=1` draws a plain grey mannequin
instead, for judging shape, and `hair=0` leaves the hair out.

Everyone has a natural [resting face](face-controls.md#at-rest) and blinks and looks around in games.
Every part of the face can be moved, and faces follow hormones, age and weight:
see [face-controls.md](face-controls.md).

## Under the skin
`BodyScan::builtin().fit(..)` puts real bones, muscles and organs inside any person: [inner-body.md](inner-body.md).

## How it works
- **Body**: Meta MHR scan space (Apache-2.0, shipped cooked in `crates/foreplay-people/data`).
  Component 1 is the female(+)/male(−) build axis (value from Persona's fitted presets); component 0
  (overall mass) is bisected to hit the requested mass at a Siri density for the body fat. The other
  components are random within the population spread, so every seed is a different person.
- **Body sliders** (`PersonRecipe::body`, a `BodyShape`): 19 areas (`BodyArea`: shoulders, neck, ribcage, back,
  chest, bust, waist, belly, hips, buttocks, thighs, calves, arms, leg and arm length). Each moves its own tape
  measurement by a set number of centimetres per step and leaves the other 18 within 0.1 cm
  (`tests/body_shape.rs`). `Person::tape` reads the measurements back. -2 to 2 is the everyday range, 5 the limit.
  The step sizes are our estimate of one standard deviation among adults, not taken from a survey table.
  The recipe's mass is matched before the sliders; `Person::mass_kg` reports the finished body.
- **Sculpted form** (`PersonRecipe::sculpt`, 1 by default): the scan average is blurry, so the body takes the chest,
  waist, back and seat of Blender Studio's CC0 woman and man, laid onto our mesh. 0 is the plain scan.
- **Real measurements** (`PersonRecipe::measured`, 1 by default): sliders that bring an average body to what 1,986
  women and 4,082 men of the ANSUR II survey measure at that height and weight. Under a body mass index of about 19
  weight comes off flesh and muscle, not off the ribs. Very thin bodies are set by eye: the survey has none.
- **Named builds** (`BODY_TYPES`, 33): women Petite, Wisp, Reed, Runway, Runway second cut, Runway first cut, Willow, Runner, Classic, Classic slim,
  Hourglass, Straight, Pear, Lifter, Curvy, Full, Grand, and the earlier "Classic, first cut"; men Rail, Wiry, Slack,
  Compact, Lean, Everyman, Swimmer, Statue, Bodybuilder, Titan, Stocky, Dad, Giant, Tower, Colossus. From 43 to
  195 kg and 1.50 to 2.08 m. `recipe.with_first_build(b)` gives a build as it was before the sculpted form.
  `body_type("Statue").unwrap().recipe(seed)` makes a new person with that build, `recipe.with_build(b)` puts it on
  someone you have. Bodies are adults only and smooth at the groin, as if under underwear.
- **Hormones** (`PersonRecipe::set_hormones`): estrogen and testosterone, two separate sliders from 0 to 1. Typical
  levels for the build change nothing; the rest widens hips or shoulders, moves fat and grows muscle.
- **Life** (`PersonRecipe::set_life`): age (18 to 95), fitness and weight. `Life::at(t)` runs through a whole adult
  life with one slider, `Life::stoop` adds the posture. Age lowers chest, belly and seat, thins the limbs and
  rounds the upper back. Both kinds write into the recipe's own fields and can be moved
  back without a trace.
- **Layers** (`PersonRecipe::layers`, a `BodyLayers`): 17 muscle groups (left and right apart), `tone` (how sharply
  muscles show), 13 fat pads in centimetres and 15 bones in standard deviations, each on its own. Muscles and tone
  need Persona (`persona_person` or `defined_person`).
  How strongly hormones, life and layers act is our estimate, set by eye.

![Hormones](body-hormones.jpg)
![Range](body-range.jpg)

- Every person has real calves: the two heads of the muscle swell high at the back, fuller in people with more
  muscle (`calf_muscles`), and narrow to the heel tendon. `pelvis_forward` carries the hips further under the ribs.
- **Muscle definition**: `people_bridge::defined_person(&recipe, None)` adds Persona's surface muscles from the
  recipe's `body_fat` and `muscle`. `persona_person` does so for every recipe that uses the sliders.
- **Head shape**: the scan average face is soft (wide, pudgy noses and jaws). Every person's head
  starts from Blender Studio's CC0 realistic female/male sculpts (Human Base Meshes, by Dan Ulrich)
  wrapped onto the MHR mesh (`data/cc0_heads.bin`, `PersonRecipe::sculpted_head`, default 1), and the
  MHR head components then vary it per person.
- **Face measurement**: `FaceMeasure` reads ten midsagittal landmarks and the same proportions from a Person's neutral skin; `FaceLandmark` names them. Measured targets from six local reference characters, what current sliders reach and the gaps are in [reference-face-measurements.md](reference-face-measurements.md) (or the [illustrated page](reference-face-measurements.html)).
- **Fitted reference faces**: the six scan-bearing body presets now carry a fitted 170-number GNM face plus a dense numeric face warp (`face =` / `face_warp =` in the `.fpbody`). As-built gate 99.21–99.43 % landmark likeness, silhouettes 0.990–0.998: [reference-face-fits.md](reference-face-fits.md) · [the numbers](reference-face-fits.json) · example `cargo run --release -p foreplay-people --example face_reference_fit`.
- **Scanned faces** (`PersonRecipe::scan_face`, 0 to 1, default 0): faces from Google's GNM Head (Apache-2.0),
  learned from real head scans and carried onto the MHR mesh (`foreplay_people::scan_face`). At 1 the seed picks
  a person from the real spread of noses, jaws, eyes and ears, and it replaces the CC0 sculpt and the MHR head
  components. The face gets fuller or leaner with the person's body mass index (`ScanFaces::set_weight`). `Person::with_scan_face(&recipe, &numbers)` takes 170 numbers of your own, for example from a fit.
  `PersonRecipe::random_scanned(seed)` is a random person with one, and picks a skin tone that goes with the face:
  deep tones come with a clear share of the group they are common in, other mixes run fair to tan.
  `SCAN_CAST` holds named people we want to keep (Paloma, Freya, Marisol, Imani, Mina, Yuna, Kenji, Ren), built with
  `scan_person("Mina")`. `ScanFaces::leaning` makes a face for one group: averages look mild, so go 1.5 to 2 times as far.
  `ScanFaces::shape(&mut face, &[(ScanFeature::JawWidth, -2.0)])` changes one of 16 measurements (face, jaw, chin, eyes,
  nose, mouth, brow), counted in standard deviations among real people. The other measurements stay put and the rest
  of the face follows as it does in real people. `people_bridge::scan_person_params` gives the named people their age, brows, lips and hair.
  `people_bridge::scan_face_offsets` puts the same face on the lod0 hero mesh.
- **Scanned expressions**: `Person::set_scan_expression(ScanExpression::Smile, 0.9)`. 20 averages from the same
  scans plus a closed-lip smile. Brows, eyes, cheeks and mouth move together, so they look calmer than a muscle mix.
- **Head size**: the scan mean is about 8.4 heads tall because its skull is low. `head_size_offset`
  brings every person to an adult's 7.2 to 8 heads (`PersonRecipe::head_size`, default 1).
- **Persona layer** (`foreplay_persona::people_bridge`): `persona_person` adds Persona's face sculpt
  sliders (straighter, finer noses; softer jaws and fuller lips for women, firmer jaws and brows for
  men); `shapely_person(recipe, 1.0)` also slims a wider waist toward the CC0 sculpts' waist-to-hip
  ratio (women 0.67, men 0.82; our population average is about 0.77 and 0.97) at the same height and
  mass; `people_face` gives Persona eyeballs, lashes and brows on posed skin.
- **Skeleton**: Genny (`foreplay-anatomy`). `fit_dna` fits Genny's skeleton to the body's joints and
  `GennyBody::from_rigged` rigs the skin to Genny bones, so `Person::anatomy` can drive
  `foreplay_render::anatomy::GennyCharacter` for muscle and fat motion.
- **Face**: `FaceMuscles` names the facial muscles (FACS action units: frontalis, corrugator,
  orbicularis oculi/oris, zygomaticus major, levator labii, depressor anguli oris, risorius, mentalis,
  jaw). Each drives MHR's learned expression shapes. The muscle→shape table was read off the shapes
  (where they move, which way); smile is capped at 0.6 of MHR's shape, which reads as a grimace at 1.
- **Motion**: idle/walk curves written from gait references (hand-tuned, not capture); run is Genny's
  protocol run cycle.
- **Pelvic anatomy**: a sex-specific adult external layer from `Person::pelvic` (woman: mons
  pubis, labia majora/minora, clitoral hood and glans, vestibule; man: penis, glans, urethral
  meatus, scrotum). It is procedural Rust — no asset data — sized from height and body fat,
  ray-attached to the person's own pelvic skin and skinned with the body (no separate rig).
  On by default; `Person::real_genitalia = false` skips it for far crowds (like `real_hands`).
  Resting external forms only; see [pelvic-anatomy.md](pelvic-anatomy.md).

- **Living skin** (`LivingSkin`): skin that slides, folds, sweats, flushes and shivers, with a dial for
  each: [living-skin.md](living-skin.md).
- **Jiggle** (`Jiggle`): fat and slack muscle lag, swing and settle on every body, and the chest
  breathes: [jiggle.md](jiggle.md).

## Costs (this container, one CPU core, release)
- Build a person: 100 to 270 ms (shape + mass + Genny skeleton fit + rig), the thinnest take longest. Do it at load time.
- `shapely_person`: about 0.65 s more (tape-measure fit); build on a worker thread.
- Pose + skin 18,439 vertices: 0.13 ms; render mesh 0.25 ms (`people_bench`).

## Hands and feet

`Person::mesh` replaces the scan's smooth gloves with hands that have knuckles, tendons and nails
(`Person::real_hands`, on by default; turn it off for far crowds). Set `Outfit::barefoot` for feet with
real toes instead of shoes. Both ride on the body, so they fit every shape and pose.
For clothes with a mesh of their own (`Dressed`, `LooseGarment`), call `person.set_outfit(person.outfit.base_body())`:
the body is then plain skin from neck to toes, smooth like a doll's, with no painted clothes under the real ones.
The fingers bend with Genny's finger bones: every built-in motion has relaxed hands, and
`motion::curl_fingers(&mut pose, amount)` closes them (1 = a loose fist). They come from
Persona's anatomy layer: `cargo run --release -p foreplay-persona --example cook_hands_feet`, then
`scripts/people/cook_hands_feet.py`, which writes `crates/foreplay-people/data/hands_feet.fphf`.

The pelvic layer adds ~19.5k vertices / 38.4k triangles for a woman and ~1.9k / 3.7k for a man
per rendered person (`Person::pelvic`); `real_genitalia = false` removes exactly that block.
`cargo run --release -p foreplay-people --example pelvic_study -- OUT_DIR` renders an owned CPU
proof sheet at 1200 × 1400 (2× supersampled; front / three-quarter / side for both, vulva
close-up + zoom, layer-off base, male side close-up, underside and glans close-ups).
`Person::set_pelvic_state(PelvicState { .. })` rebuilds the layer in a procedural
stretching/erection or labial-spread/vestibule-open test state.

## Known gaps
- Against the survey, very heavy women are still about 2 cm narrow at the shoulders and 4 cm thin at the neck.
- Fat and muscle follow the bones; on this fast path they do not swing or press against each other
  (`GennyCharacter` has the tissue solver).
- Eyeballs, lashes and brows come from Persona (`people_face`); the game crowd draw path does not use
  them yet. No teeth or tongue.
- No real hair, clothes, or textures yet: `skin_albedo` is a flat tone stand-in for Matsynth skin.
- Face muscles are a linear control layer on learned shapes; a physical face-muscle simulation is next.
- The optional pelvic soft-tissue slice (`foreplay_anatomy::pelvic_system::with_pelvic_system`) adds
  hollow canal/urethra tets, activation-group sleeves, fibre guides and a lumen-wall skin bound to
  those tets through the existing AnatomyAsset/bridge/solver path — first vertical slice only: canonical proxy muscle lofts (4 bilateral pairs) and anus quadrant groups were added,
  but no erectile bodies, no mesh-level introitus cut and no full `Person::mesh` coupling yet. Latest GPU gates: canal
  19.17 %, anal 18.71 %, foreskin best ring 4.74 %, scrotum 4.57 %, anus quadrants 1.74 %; external-layer skin coupling
  max 9.39 mm, introitus −11.10 %. See [pelvic-system.md](pelvic-system.md) or the [illustrated check](pelvic-system.html).
- Vulva surface pass 5 (base 00de1b13): cleft-wrapped anus apron attempt —
  geometric gates passed but the render was a flat perineal "tongue", so all
  code was reverted. Record + measured failure causes + next-shape suggestion
  in [vulva-shape-pass-5.md](vulva-shape-pass-5.md). Documents the introitus
  opening-size evaluation (12.5×7.9 mm may be slightly too open).
- Vulva surface pass 7 (base 1c7cdb6c): last anus attempt — actual connected
  body-triangle disk (BFS), 6-vertex boundary loop, two inward rings + tet
  first ring + throat. Geometry gates/loop counts worked ([6,6,58,560],
  7 hidden body tris) but close-up showed long vertical sliver funnel.
  Reverted fully; anus effort stopped per lead. Record in
  [vulva-shape-pass-7.md](vulva-shape-pass-7.md).
- Vulva pass 18 (base a308479e): smoothstep mound profile, majora shoulder
  masked (global midline row max restored), thin low minora gaussian lips.
  Depth 6.60/4.38/1.73/8.05 mm; row-max assert reactivated. `p18` renders.
  Shell/BVH, state-open, collar audits still open: [pass 18](vulva-shape-pass-18.md).
- Vulva pass 17 (base 6d1150e0): scalar base rebuilt as single central mound
  + ±4mm groove gaussians (old hood band/glans/minora scalar removed);
  measured recesses 6.69/4.42/1.71/8.01 mm vs ref 6.7/4.4/1.7/8.0. Wings gone;
  plateau artifact at top. New depth gate. `p17` renders; [pass 17](vulva-shape-pass-17.md).
- Vulva pass 16 (base 8ba695d3): rescaled prepuce shell RX .00145h/RY
  .0030h/PHI1.25 (3.47×6.98‰), band deleted → small central arch, large
  tongue gone but still arch/fang and minora wings dominate; calibrated
  single-mound target (6.9×10.3‰ complex; prepuce 0..+7mm) not reached.
  Reverted, docs only: [vulva-shape-pass-16.md](vulva-shape-pass-16.md).
- Vulva pass 15 (base d4fe6b6c): second route — (A) folded minora leaf
  shells replacing scalar crest → oval pads, rejected; (B) moonshot-14 H1
  closed rolled-section hood, scalar band deleted (425v/846t, boundary 0,
  Euler 2) → huge pointed shield/cowl, rejected. All reverted; docs only:
  [vulva-shape-pass-15.md](vulva-shape-pass-15.md).
- Vulva pass 14 (folded-shell phase, base bc0261e8): isolated closed hood
  leaf-shell (206 v / 408 t, manifold boundary 0) prototyped; interpenetrated
  old hood field (shards) or, with old hood dropped, read as bulky cowl.
  Wings persist with hood amplitude ~0 → they are neighbouring support, not
  the hood band. Reverted; 12 schemes listed. [vulva-shape-pass-14.md](vulva-shape-pass-14.md).
- Vulva visual review pass 14 (base bc0261e8): matched-scale audit against
  re-rendered original Vicky/Mandy/Nicole rest meshes (tight ortho 0.06H /
  0.032H and 3/4, under, low-front, lateral, perineum views; kept outside the
  repo). Adds a `vulva_review` example, 15 current `vr14-*.png`, an annotated
  gap map and `vr14-measurements.json`. Reference re-read: the 6.5×13.9‰
  "clit envelope" is the whole complex; the visible shape is a **central
  mound with ±4 mm grooves** (midline +2.8 mm vs −3.9 mm), not twin ridges;
  33 % back-facing / 18.9 mm² double-hit undercut exists in the reference,
  ours is a height field (0); neutral hole 6.3×4.0‰ and the open state does
  not change it; throat ring 17.4 mm wide; anus visible at ~clit height in
  the reference, our anchor is ~66 mm too low. Gate audit and priorities in
  [vulva-visual-review-14.md](vulva-visual-review-14.md). No anatomy changed.
- Vulva surface pass 13 (base 2602736d): final review only — lateral band
  taper trial (.55 sides + rx .00295) did NOT change the winged silhouette
  (support extent); reverted, no code change. Accepted-state summary/gallery
  in [vulva-shape-pass-13.md](vulva-shape-pass-13.md). Stop structural changes
  here per lead; remaining issues listed there.
- Vulva surface pass 12 (base c1955a54): new independent built-mesh gate
  (11×11 box-mean residual component) measures clit relief 0.0032×0.0127 h
  (aspect 4.0); top hood amplitude ×top_soft (1−0.5 smoothstep) — wings only
  modestly reduced. People 25/25, coupling .8641. `p12-*.png`;
  [vulva-shape-pass-12.md](vulva-shape-pass-12.md).
- Vulva surface pass 11 (base f23cb43b): elliptical clitoral hood arc
  (.0027×.0083h) + tall/narrow glans (.00145×.0032h) → envelope 6.8×13.66‰
  vs ref 6.5×13.9; minora span 9.6→5.6‰ (toward 4.5). New clit envelope +
  labia dimension gates; people 24/24, coupling .8641. `p11-*.png`;
  [vulva-shape-pass-11.md](vulva-shape-pass-11.md).
- Vulva surface pass 10 (base 79d7a628): measured original Vicky/Mandy/Nicole
  body meshes (shape keys eval, modifiers off; vertex-group extents per-mille H)
  → biggest gap labia minora span 25.0‰ vs 4.5‰ ref; fixed 25.0→9.6‰; majora
  side 11.0→15.6‰ and inner gap 9.0→2.4‰. Chart
  `figures/vulva/p10-audit-overlay.svg`, metrics
  `docs/people/vulva-reference-metrics.json`; [vulva-shape-pass-10.md](vulva-shape-pass-10.md).
  Clitoral complex still too round (8.8×8.8 vs 6.5×13.9‰).
- Vulva surface pass 9 (base f99995a5): attempted clitoral-hood undercut —
  18-angle thin ribbon from hood-crest grid vertices, 3 inward rings to
  R=0.0021h over the glans top. Coverage measured +7.28 mm, boundary
  components [2,2,2,4,30,58,560], but render showed large bright "cat ear"
  flaps; fully reverted. Record [vulva-shape-pass-9.md](vulva-shape-pass-9.md).
- Vulva surface pass 8 (base b9944955): bright oval diagnosed as throat; throat
  truncated to 2 rings and tint darkened to 0.55 (shadowed hole rather than
  bright disc), collar tint desaturated slightly. Gates unchanged (people
  23/23, coupling .8678). Bright top cap / collar facets remain; undercuts not
  attempted. `figures/vulva/p8-*.png`; [vulva-shape-pass-8.md](vulva-shape-pass-8.md).
- Vulva surface pass 6 (base 76c22f69): neutral introitus tuned down 16 %
  (inner .00375→.00315 h, aperture .00315×.001995 h = ≈10.5×6.6 mm), minora
  centre 0.0035→0.0032 h; coupling ratio .8678 (<.95), opening gate pass,
  people 23/23. Renders `figures/vulva/p6-*.png`; [vulva-shape-pass-6.md](vulva-shape-pass-6.md).
  Anus / undercuts still not implemented.
- Vulva surface pass 4 (base d3f6d11a): fixed the missing `* h` in the shared
  canal/anal ring helper (previous visible throat ring radius was 0.00375 m,
  not 0.00375h = 0.00624 m; alignment gate had only checked centre). New
  `figures/vulva/p4-*.png`. Local-frame external-anus patch was attempted and
  **reverted** (flat-plate render); see [vulva-shape-pass-4.md](vulva-shape-pass-4.md).
- Vulva surface pass 3 (base 36406646): coupling gate restored to <0.95 on the
  rim/skin band (506 grid verts, ratio 0.8623; full band incl. throat 0.9534
  reported separately); 1.25× larger introitus aperture + matched canal ring
  (inner 0.00375h). Renders `figures/vulva/p3-*.png`; details in
  [vulva-shape-pass-3.md](vulva-shape-pass-3.md). External anus/perineum and
  undercuts remain open.
- Vulva surface pass 2 (base d9be5579): real introitus aperture cut through the
  height field **and** the body skin underneath, rolled rim collar and throat
  lining aligned to the tet `pelvic_canal_wall` first ring (shared constants and
  circle helpers); through-hole / rim-continuity / tets-alignment gates. Renders
  `docs/people/figures/vulva/p2-*.png`; details in [vulva-shape-pass-2.md](vulva-shape-pass-2.md).
- Vulva surface pass 1 (base 4b67bbd9): urethral meatus pit, narrower clitoral hood
  + glans cleft/frenulum, labia minora convergence and fuller majora/sulcus, warmer
  mucosal tint, and `Person::rebuild_pelvic()` after body-wrap offsets.  Renders in
  `docs/people/figures/vulva/`; full audit in [vulva-shape-pass-1.md](vulva-shape-pass-1.md).
- Read-only study of the local penis/vulva `.blend` references and the Rosebud attachment/wrap, weighting and opening-detection pipeline (measurements and next fixes only — no data imported): [anatomy-reference-audit-2.md](anatomy-reference-audit-2.md).
- Pelvic anatomy is a resting external layer: no canal, hair, texture, state controls or secondary
  motion yet. Painted clothing passes its colour through (the default pelvis is painted `Bottom`), and
  there is no garment occlusion; see [pelvic-anatomy.md](pelvic-anatomy.md).


## In games
- `fpkit new` projects get plugin `persona-people` (tag `sandbox`); the island showcase then turns its
  passers-by into Persona people (`play/crowd.rs`, `Crowd::use_persona_people`) and the player into
  one of the cast (`play/people.rs`: `PLAYER`, `TOWN`). Without a plugin
  list the showcase keeps its imported townsfolk models.
- Standalone copy (GPL-3, with the GPU tissue solver as `genny-tissue`): github.com/xirtus/genny.

## Named people and face looks

Ask for someone from the house cast by name, and get the same face every time. People come in named sets
(`CAST_SETS`):

```rust
use foreplay_persona::face_cast::{cast_member, cast_person, CAVEPEOPLE};
let rosa = cast_person(cast_member("Rosa").unwrap())?;   // a posable `Person`
```

The "cavepeople" set: Rosa, Marina, Violet, Lime, Peony, Azure, Jade (women), Basil, Sol, Cobalt, Clover, Amber,
Ember (men), are soft and cartoonish on purpose. The "first real" set (`FIRST_REAL`: Iris, Freya, Naomi,
Mei, Alma, Wren, Marco, Theo, Kofi, Jun, Dorian, Ellis) is the first true-to-life generation, kept as it is.
The "real" set (`REAL`: Nova, Sky, Amara, Yuki, Luca, Finn, Kwame, Ren) has wider eyes with a low inner corner,
clustered lashes, and each person's own brows, features and make-up (their `Groom`). The "v3" set (`V3`: "Iris v3",
"Wren v3", "Nova v3" and so on) has the ten women of those two sets again with a softer jaw, higher brows and larger eyes. The "eighth wave" set
(`EIGHTH_WAVE`: Carmen, Isolde, Priya, Lark, Saffron, Tamsin, Petra, Linnea, Odette, Agnes, Bruno, Milo, Rafael,
Viktor, Edmund) sets our own controls finely over the learned head. The newest and most lifelike set is "lifelike"
(`LIFELIKE`: Lucia, Elowen, Leila, Fern, Maeve, Astrid, Greta, Hazel, Celeste, Edith, Otto, Oscar, Diego, Stefan,
Walter, Gordon): the same controls over scanned head shapes, from the twenties to the seventies, lean to heavy.
Start there. Older sets stay as they are, so a game keeps its faces.

`people_bridge::persona_person(&PersonRecipe::random(seed))` makes anyone else. A `FaceRange` places each person
between women and men, young and old, lean and heavy, over scanned head shapes; the features lean toward groups that
the skin tone is common in, and most people run fair to tan. All 116 `FaceSculpt` controls work on
top of any face. `EyeShape` is `Almond` (women), `Level` (men) or `Round` (the older sets). No outside mesh, texture
or morph data beyond the notices in `crates/foreplay-people` is in them.

See a face in the portrait renderer (`--cast NAME`, `--person SEED [--expr smile]` or `--look NAME`):

```sh
cargo run --release -p foreplay-persona --example persona_face_portrait -- out.ppm --person 21
```

Use `--scan-cast Mina` for one of the named scanned people. Add `--scan SEED` for a scanned face on a cast member's or a generated person's styling, and
`--scan-expr Smile=0.9` for a scanned expression.
