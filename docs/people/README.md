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

## How it works
- **Body**: Meta MHR scan space (Apache-2.0, shipped cooked in `crates/foreplay-people/data`).
  Component 1 is the female(+)/male(−) build axis (value from Persona's fitted presets); component 0
  (overall mass) is bisected to hit the requested mass at a Siri density for the body fat. The other
  components are random within the population spread, so every seed is a different person.
- **Head shape**: the scan average face is soft (wide, pudgy noses and jaws). Every person's head
  starts from Blender Studio's CC0 realistic female/male sculpts (Human Base Meshes, by Dan Ulrich)
  wrapped onto the MHR mesh (`data/cc0_heads.bin`, `PersonRecipe::sculpted_head`, default 1), and the
  MHR head components then vary it per person.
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

## Costs (this container, one CPU core, release)
- Build a person: ~120 ms (shape + Genny skeleton fit + rig). Do it at load time.
- `shapely_person`: about 0.65 s more (tape-measure fit); build on a worker thread.
- Pose + skin 18,439 vertices: 0.13 ms; render mesh 0.25 ms (`people_bench`).

## Hands and feet

`Person::mesh` replaces the scan's smooth gloves with hands that have knuckles, tendons and nails
(`Person::real_hands`, on by default; turn it off for far crowds). Set `Outfit::barefoot` for feet with
real toes instead of shoes. Both ride on the body, so they fit every shape and pose. They come from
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
- Eyeballs, lashes and brows come from Persona (`people_face`); the game crowd draw path does not use
  them yet. No teeth or tongue.
- No real hair, clothes, or textures yet: `skin_albedo` is a flat tone stand-in for Matsynth skin.
- Fingers follow one Genny carpal bone, so hands stay open in every pose.
- Face muscles are a linear control layer on learned shapes; a physical face-muscle simulation is next.
- The optional pelvic soft-tissue slice (`foreplay_anatomy::pelvic_system::with_pelvic_system`) adds
  hollow canal/urethra tets, activation-group sleeves, fibre guides and a lumen-wall skin bound to
  those tets through the existing AnatomyAsset/bridge/solver path — first vertical slice only:
  no distinct muscle-loft groups or external anus ring yet; the GPU gates now show a 21 % lumen contraction and external-layer introitus response (8 mm max displacement, −8.1 % aperture)
  when the canal-wall group is activated under `GennyConfig::pelvic()`. See [pelvic-system.md](pelvic-system.md).
- Pelvic anatomy is a resting external layer: no canal, hair, texture, state controls or secondary
  motion yet. Painted clothing passes its colour through (the default pelvis is painted `Bottom`), and
  there is no garment occlusion; see [pelvic-anatomy.md](pelvic-anatomy.md).

## In games
- `fpkit new` projects get plugin `persona-people` (tag `sandbox`); the island showcase then turns its
  passers-by into Persona people (`play/crowd.rs`, `Crowd::use_persona_people`). Without a plugin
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
Ember (men). `people_bridge::persona_person(&PersonRecipe::random(seed))` makes anyone else: each
person mixes two of the `FACE_LOOKS` (soft, striking; strong, lean, rugged) and adds their own
variation. That table is the only place that sets the style of generated faces, so a look can be
changed or removed there without touching code. The looks are slider values on our own head; no
outside mesh, texture or morph data is in them.

See a face in the portrait renderer (`--cast NAME`, `--person SEED [--expr smile]` or `--look NAME`):

```sh
cargo run --release -p foreplay-persona --example persona_face_portrait -- out.ppm --person 21
```
