# Adult external pelvic anatomy (`foreplay-people`)

**Mode:** ENGINE R&D. **Owner:** `crates/foreplay-people/src/pelvic.rs`.
**Authority:** `foreplay-people` owns the person mesh and its layers; Genny
(`foreplay-anatomy`) owns the fitted skeleton and the pose. **License:**
MPL-2.0 (this repository). No reference asset bytes are present in the crate.

`foreplay-people`'s MHR body is the sex-neutral adult scan surface. It had no
sex-specific external pelvic anatomy: `Person::mesh` returned the scan skin
plus optional hands/feet. `Person::pelvic` now adds a clean-room procedural
layer for the same body and pose path.

## What it is

| | female | male |
| --- | --- | --- |
| forms | mons pubis, labia majora, labia minora, clitoral hood, glans, vestibule and external introitus, posterior fourchette | penis shaft, glans, coronal sulcus, urethral meatus (recessed slit), scrotum, two testicular lobes, median raphe |
| rest geometry | ray-projected height field over the anterior pelvic skin: 49 × 61 = 2,989 vertices, 5,760 triangles | swept elliptical shaft (28 path stations + 11 glans rings, 16 around) with a meatal pit; closed two-lobed scrotum (13 × 24 rings): 900 vertices, 1,792 triangles |
| storage | generated at `Person::new`; nothing shipped | same |

Both are closed-form, deterministic and parameterised from:

* **Genny landmarks**: `pubis.L/R` tail midpoint gives the symphyseal height
  (`y_pubis` ≈ 0.506 × rest height on the tested bodies). The front skin
  under each candidate grid point is found by a ray cast against the person's
  own rest triangles (not a fixed coordinate).
* **Standing height `h`**: all lengths and radii are fractions of `h` (see
  the parameter table below), so 1.5 m, 1.66 m, 1.8 m, 1.95 m bodies scale
  together. No screen-space scale is involved.
* **Body fat**: the mons pad and labia majora cushion grow with
  `recipe.body_fat`; a small suprapubic-fat term shortens the exposed shaft
  for heavier builds. The body's mass axis changes the skin surface itself,
  which moves the ray-hit attachment with it.
* **Seed**: small (≈ ±8 %) variation in shaft length/girth, labial and
  clitoral-hood prominence, and scrotal size; the left scrotal lobe sits a
  little lower and wider. Same seed → same layer.
* `recipe.sex >= 0.5` selects the male form, the same threshold
  `Outfit::random` already uses for `sex < 0.5 → female`. Mid-axis recipes
  get the nearest form; there is no blended morphology.

### Control

```rust
let mut p = Person::new(&PersonRecipe::woman(42, 1.68, 61.0))?;
let mesh = p.mesh(&p.rest_skin());   // with the layer
p.real_genitalia = false;            // far crowd / garment LOD
let bare = p.mesh(&p.rest_skin());   // the previous mesh exactly
```

* `Person::real_genitalia: bool` — default `true`, mirrors `real_hands`.
  Toggling only appends/omits the layer: the length of index/vertex arrays
  changes, earlier content is unchanged (tested).
* `Person::pelvic: PelvicAnatomy` — public read-only data for tooling:
  `form`, `rest_positions`, `triangles`, and accessors for colour tint and
  host anchor. Both forms are always built (the build is cheaper than
  re-ray-casting at draw time); only the mesh path checks the toggle.

### Attachment and pose

Every generated vertex has a `Bind { tri, bary, local, rest_area2 }`:

* `bary` is its anchor point on a host skin triangle (the first front-facing
  hit of its column ray for the vulva height field; the pubic root triangle
  for the penis and scrotum);
* `local` is its offset from that anchor in the rest triangle's frame
  (edge, in-plane, normal), expressed in local coordinates, so a rigid body
  motion carries it exactly;
* at pose time the anchor is rebuilt from the posed skin and the frame is
  rebuilt from the posed triangle; offsets scale with √(posed area / rest
  area), so the layer stretches with the skin.

The female surface is displaced along world +Z at rest (then expressed in
the local triangle frame), not along the local normal. In the concave crotch
the skin normals tilt sideways and a normal-offset height field folds over
itself; a frontal lift keeps `(x, y)` single-valued on every tested body.
The height field is feathered to zero toward its rim; the rim is 0.13 mm
(0.00008 h) above the scan skin so it cannot z-fight, and is tangent to it
(no visible step, no hole, no hidden host faces). With the layer off, no host
triangle is hidden or changed.

For the vulva, the grid is ray-cast over the anterior pelvic window. Start is
`y_pubis + 0.030 h`; bottom starts at `y_pubis − 0.028 h` and is **lifted**
per body (in 0.0012 h steps) until all 2,989 rays hit front-facing skin. That
avoids the concave crotch floor (measured: below ≈ −0.033 h the ray map jumps
several centimetres across a single grid row on the test bodies). The
feather is in grid coordinates, so the silhouette stays closed after a lift.

Deformation follows the existing `Person::skin` linear-blend result: the
layer binds to Genny-skinned host triangles, not to a second rig and not to
fixed bone weights of its own. Normals are recomputed per pose from the
layer's triangles; UVs and colours are taken from the anchor host vertex.

### Colour

Each vertex takes the host anchor's `Person::mesh` colour (painted outfit or
skin) and multiplies by a small mucosal tint: inner labia / vestibule / glans
(female) and glans / meatus (male). The tint is multiplicative so a dressed
person stays the cloth colour — the default `Outfit` paints the pelvis as
`Bottom`, so the default mesh shows the layer as a cloth-coloured contour and
never as genital-coloured skin over trousers. For an anatomy proof, use an
outfit whose top/bottom/shoes colours equal `skin_albedo()` (the
`pelvic_study` example does exactly that).

No texture or UV island is authored for the layer. UVs reuse the host
anchor's texture coordinate (same choice as `extremities.rs`), so a future
skin atlas does not need a new island; stretching there is a known draft
limitation.

## Clean-room provenance and license boundary

The local reference directory `/Users/xmacbookm5/Projects/persona/anatomy/`
is **reference only, license-unresolved** (no LICENSE/receipt; see
[the audit](../persona/anatomy-reference-tools.md)). It was opened read-only
in headless Blender; only measurements/topology/structure were recorded.
Nothing from it was copied, converted, imported or committed, and no code
from it was used. No reference mesh, vertex, weight, shape key, rig, texture
or script data exists in this repository.

Reviewed files (sha256 prefix, bytes):

| file | sha256 | read-only observation |
| --- | --- | --- |
| `penis_simple_v2.2.blend` | `512d5f6f…` | 1,808 v / 3,552 tris base cage, 62 open boundary edges, 1 mesh object; object-space bounds 10.05 × 38.94 × 16.54 cm — a **stylised/exaggerated** prop (nearly 39 cm long), not used as a size target; per-segment bone chain and foreskin controls noted as concepts only |
| `V_and_A_V1_hhlseWs.blend` | `96087790…` | 804 v / 1,568 tris base cage, 38 open boundary edges, 165-bone helper rig; includes the **anal** region and is 7.68 × 14.47 × 13.36 cm overall — its bounds are a patch including anus, not a vulva measurement; not used |
| `GN_Tools_2.8.23.zip` | `c2b5ae35…` | Blender add-on (MHJ Studio) for Geometry Nodes bone dynamics / soft bodies / NPR; no anatomy geometry, no anatomical measurements; "BODY JIGGLE" is a soft-body preset idea only |
| `Wiggy_0.2.1.blend` | `4328183f…` | Geometry Nodes soft-body demo file (jelly, bobble, lobes, etc.), no anatomy objects; README says "MIT with Commons Clause"; not used or copied |

The *ideas* taken from the tools are non-geometric: separate layer with a
simple visibility switch (audit), and secondary soft-tissue motion as a
future topic (GN Tools / Wiggy). None of those controls or rigs are
implemented here.

### Observed landmarks used by the design

Measured in headless Blender and in `foreplay-people` probes (woman
1.66 m / 60 kg and man 1.78 m / 78 kg unless noted):

* `pubis.L/R` tail midpoint = 0.506 h; anterior skin at that height is at
  z ≈ 0.045–0.06 h depending on build (woman 1.66: z ≈ 0.050 h; man 1.78:
  z ≈ 0.060 h).
* Anterior skin is single-valued over the vulva window
  (`y_pubis + 0.030 h` down to `y_pubis − 0.028 h`): on 7 tested builds
  (female 1.50/1.60/1.66/1.80 m, male 1.62/1.78/1.95 m) every sample hit.
  At `−0.033 h` and below, the crotch floor is concave/deep and the front
  ray map is discontinuous (e.g. z = 0.007 at centre vs 0.09 at the sides
  for woman 1.66), which is why the bottom of the height field is kept
  above it and adaptive.
* The MHR rest surface is featureless there (no folds; base clay render
  checked), so the whole relief is original.
* Genny's own surface-only internal anatomy (`foreplay-anatomy`) is
  untouched; the new layer is external, render-mesh-only.

### Original design parameters (all × standing height h unless noted)

| female feature | peak lift |
| --- | --- |
| mons pubis | `(0.0006 + 0.010·bf) h` (= 5.6 mm at bf 0.28, h 1.66) |
| labia majora | `(0.0020 + 0.0060·bf) h · seed` (= 6.1 mm) |
| labia minora | `(0.0008 + 0.0015·seed) h` (= 3.8 mm) |
| clitoral hood / glans | `0.0018 h · seed` / `0.0012 h` (3.0 / 2.0 mm) |
| vestibule / introitus recess | `−0.0009 h` / `−0.0010 h` |
| grid | x ±0.0215 h; y −0.028 h … +0.030 h; 49 × 61 samples |

| male parameter | value |
| --- | --- |
| exposed flaccid length | `0.051 h · seed · fat` (≈ 9.1 cm at h 1.78, seed mean) |
| buried root | `0.011 h` |
| shaft radius (mid) | `0.0084 h · seed` (girth ≈ 9.4 cm at h 1.78) |
| glans length / radius | `0.0138 h` / ×1.06 of shaft at the corona, with sulcus |
| resting direction | 15° forward of vertical at the root → 3° at the tip |
| meatus | sagittal slit: 0.7 × 2.4 mm, recessed 2.2 mm |
| scrotum | rx 0.0148 h, ry 0.0215 h, rz 0.0115 h, centre 0.0330 h below root; left lobe 0.0022 h lower; median raphe groove |
| seed variation | length 0.92–1.08, girth 0.94–1.06, scrotum 0.94–1.06 |

Sanity target for the adult male mean: published systematic review of 15,521
men reports ≈ 9.16 cm flaccid length and ≈ 9.31 cm flaccid circumference
(Veale et al., *BJU International* 2015). Our mean is in that neighbourhood;
it is **not** an anthropometric fit and does not claim population accuracy.
The female proportions follow standard clinical descriptions (mon pubis
above the anterior commissure, labia majora ~6–7 cm long flanking a cleft,
minora thin folds inside, clitoral glans ~4–5 mm); they are not measured
from a dataset. The reference `.blend` numbers above were not used as size
targets because they are stylised and include the anal patch.

## Tests and evidence

```sh
CARGO_TARGET_DIR=/tmp/genny-anatomy-detail-target cargo test -p foreplay-people
```

* `crates/foreplay-people/tests/people.rs`
  * `pelvic_anatomy_matches_sex_scales_with_height_and_is_clean_geometry` —
    both sexes, 4 body sizes; form follows sex; default on; pelvis-relative
    bounds; finite; no duplicate/degenerate triangles at rest and after
    `Motion::Walk`; boundary (open sheet for female, closed + positive
    volume for male); extent/height ratio stable across sizes.
  * `pelvic_layer_rides_pose_and_toggles_like_the_hand_layer` — `real_genitalia`
    off removes exactly the appended block; earlier vertices/indices are
    identical; unit pose normals; walk moves the layer with the surrounding
    skin (mean motion within 2 cm) and no vertex flies off.
  * `pelvic_layer_differs_between_seeds_and_body_fat_softens_the_mons` —
    seed changes shape; the same grid on a 0.38 vs 0.16 fat recipe grows
    > 1 mm; sex threshold is 0.5.
* `crates/foreplay-people/src/pelvic.rs` unit tests:
  * `a_rigid_body_motion_carries_the_whole_layer` — the binding is exactly
    covariant under a 30° Y rotation + 5 cm translation.
  * `female_rim_is_flush_and_the_male_layer_is_closed` — female boundary
    vertices sit < 1 mm from their anchor (no floating edge); the male
    layer has no boundary edges and encloses positive volume.
* Existing `real_hands_and_feet_follow_every_body_and_pose` now sets
  `real_genitalia = false` at its final "the scan mesh alone" assertion, as
  its stated purpose was to check the gloves-only base. All other existing
  tests pass unchanged.

Last run (worktree, release target dir): 2 lib + 11 integration + 1 doctest
passed. `people_showcase` still builds; `people_bench` was not rerun here.

### Visual proof

```sh
CARGO_TARGET_DIR=/tmp/genny-anatomy-detail-target \
  cargo run --release -p foreplay-people --example pelvic_study -- /tmp/pelvic-proof
```

The example is an owned CPU rasteriser (same style as `people_showcase`); it
sets outfit colours to `skin_albedo()` so the anatomy is visible and clips
the side views to the pelvis window (so the arm does not cover it). It
writes six views (`woman_front`, `woman_three_quarter`, `woman_side`,
`man_front`, `man_three_quarter`, `man_side`) plus `woman_vulva_closeup`,
`woman_vulva_zoom`, `woman_vulva_base` (layer off) and
`woman_vulva_layer` (layer only) to the output directory. Captures stay
outside the repository; no PNG was committed.

Observed in the proof: smooth layer attachment with no visible rim; female
mons/labia/cleft read as one soft surface; male shaft, glans, scrotal lobes
and median raphe read from front/three-quarter; meatus is not visible from
the front (it faces down) — verify it from below with the layer-only view.
Remaining softness is the empty untextured CPU shading, not a UV/texture
claim.

## Unresolved limits (do not overclaim)

* **No canal**: the vestibule is a recess in the surface; no vaginal or anal
  lumen, no internal tissue, no anus. No internal anatomy from
  `foreplay-anatomy` is changed.
* **Flaccid only**: no arousal, retraction, foreskin, openness, hardness or
  other state controls. The reference tools' 165-bone/24-bone rigs were not
  adopted; there are no helper bones and no shape keys.
* **No secondary motion**: soft tissue is skinned to host triangles. A
  jiggle/soft-body pass (GN Tools / Wiggy style) is future work, not done.
* **No pubic hair / texture / UV island**: colour is vertex-colour tint only;
  UVs reuse the anchor host UV (stretching there is untested against a real
  skin atlas).
* **Painted clothes**: the layer is geometry on the body, not a garment
  occluder. With the default `Outfit` the pelvis is painted `Bottom`, so the
  layer shows as a cloth-coloured contour (it does not poke as skin colour).
  Real clothing collision/occlusion is not implemented (as for hands/feet).
* Not an anthropometric population model; one mean shape per sex plus small
  seeded variation. Not claimed to be "full anatomy parity" or 1:1 with any
  reference.
