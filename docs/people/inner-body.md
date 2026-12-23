# Under the skin: bones, muscles, organs, vessels

![Outer muscles, deep muscles, organs and skeleton in one of our people](inner-body.jpg)

Any `Person` can carry a whole anatomy: 897 named parts from one real adult, fitted to that person's own skeleton,
build and body fat, in any standing pose.

```rust
use foreplay_people::{BodyScan, BODY_SCAN_CREDIT, surface_veins, limb_vessels};

let scan = BodyScan::builtin();
let mesh = person.mesh(&skin);                          // skin from Person::pose / animate
let body = scan.fit(&person, &skin, (&positions, &triangles))?;
for (part, points) in scan.parts.iter().zip(&body.positions) {
    // part.name "left femur", part.tissue Bone / Muscle / Lung .., part.triangles, part.fibres
}
let veins = surface_veins(&person, &skin)?;             // cephalic, basilic, saphenous ..: points + radii in metres
let all = limb_vessels(&person, &skin)?;                // these plus limb arteries and nerves; Vessel::tube(8) makes a mesh
```

**Show the credit** (`BODY_SCAN_CREDIT`) in any game, film or picture that shows the scanned parts: BodyParts3D is
CC BY 4.0. Licence, changes and hashes: `crates/foreplay-people/data/`. The vessels from `vessels.rs` are our own.

## How the fit works
1. Bones follow the person's joints, segment by segment, and keep their true shape. Radius crosses over ulna.
2. Soft parts blend between the bones they touch, and follow the skin more the closer they lie to it.
3. What still pokes out is moved in: bones whole, each end by a few millimetres, and the rest by a smooth field.

`tests/inner_body.rs` holds it to: under 1.25 % of points outside the skin and none by more than 8 mm, for a man of 78 kg,
a man of 112 kg and a woman of 59 kg.

## The film
```sh
cargo run --release -p foreplay-persona --example anatomy_film -- crates/foreplay-people/data/inner_body.fpan FRAMES --size 1920 1080
python3 scripts/anatomy/film.py FRAMES anatomy.mp4
python3 scripts/anatomy/film.py FRAMES still.jpg --still 1500 --title "Skeleton"
```
81 seconds from clothes to bone and back out to hair and cloth, on the CPU. `--detail 1.0` when cooking gives the
28 MB scan used for the published pictures (needs the BodyParts3D release, see `scripts/anatomy/cook_bodyparts3d.py`).

## Limits
- One fit takes seconds (about 3 s for the light scan, 20 s for the full one): do it at load, or in the background, not per frame.
- The scan is of a man. A woman gets his organs and pelvis scaled to her. Reproductive organs are left out for everyone.
- The body does not deform the parts as it moves yet: fit again for a new pose.
- The face muscles are thin in the scan, so some skull shows between them.
