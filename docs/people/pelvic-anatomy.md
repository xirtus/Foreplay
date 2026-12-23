# Adult external pelvic anatomy (`foreplay-people`)

Illustrated pelvic-system check (counts, gates, gaps): [pelvic-system.html](pelvic-system.html).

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
| rest geometry | ray-projected compact-support height field over the anterior pelvic skin: 121 × 161 = 19,481 vertices, 38,400 triangles | swept elliptical shaft (35 path stations + 17 glans rings, 24 around) with a meatal pit; closed two-lobed scrotum (19 × 32 rings): 1,876 vertices, 3,744 triangles |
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
  `form`, `state`, `rest_positions`, `triangles`, and accessors for colour
  tint and host anchor. Both forms are always built (the build is cheaper
  than re-ray-casting at draw time); only the mesh path checks the toggle.
* `PelvicState { erection, stretch, labial_spread, vestibule_open }`
  (0..=1, default 0) + `Person::set_pelvic_state(state)` — rebuilds the
  layer in a procedural deformation state for stretching / tumescence
  tests. Male: erection ×1.43 length, ×1.25 girth, shaft rises forward,
  glans engorges, scrotum lifts; `stretch` is axial traction (+30 % length,
  -8 % girth) kept separate. Female: `labial_spread` parts and flattens the
  folds; `vestibule_open` widens/deepens the vestibule and introitus.
  Values clamp. This is a geometric control layer for tests, **not** an
  anatomical simulation and not a set of reference shape keys. The
  reference tools' 165-bone/24-bone rigs were not adopted; there are no
  helper bones and no shape keys.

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
per body (in 0.0012 h steps) until all 19,481 rays hit front-facing skin. That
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

**Second fidelity pass (2026-12-22).** The first pass was a regular grid of
low-frequency Gaussian bumps. The current field uses compact-support leaves
`(1 - r²)^p` so every fold has a defined edge that meets skin with zero
slope; the union of supports is an organic shield (no rectangle). Female:
mons oval, yellow-fat cushion, anterior commissure bridge, paired labia
majora leaves, interlabial sulcus, thinner labia minora leaves with a
lengthwise undulation, clitoral hood as an arc band over a distinct glans
oval, vestibule recess + introitus dimple, posterior fourchette; small
seeded left/right asymmetry. Grid 61 × 81 (≈1.2 mm spacing at 1.66 m) in the second pass; the third pass densifies to **121 × 161 (≈0.6 mm spacing)**, matching the Houdini warning that the 61×81 grid still facets at 1200×1400 close-up.
Male: coronally flared glans over a deeper sulcus, retracted preputial
collar ring, root flare into the pubic skin, gentle distal taper, dorsal
fullness / ventral flatness, ventral urethral groove and frenulum ridge,
seeded twist, scrotal lobulations, deeper raphe, transverse rugae and
asymmetry; 24 segments around the shaft and 32 around the scrotum.
The first-pass counts were 2,989 v / 5,760 t and 900 v / 1,792 t.

| female feature | peak lift |
| --- | --- |
| mons pubis | `(0.0008 + 0.011·bf) h` (= 6.6 mm at bf 0.28, h 1.66) |
| labia majora leaf | `(0.0022 + 0.0060·bf) h · seed · ±6 % side asym` (≈ 6.4 mm) |
| labia minora leaf | `(0.0011 + 0.0016·seed) h` (≈ 4.5 mm), undulating centre-line |
| clitoral hood arc / glans | `0.0023 h · seed` / `0.0017 h` (3.8 / 2.8 mm) |
| vestibule / introitus recess | `−0.0008 h` / `−0.0011 h`; anterior commissure +0.0008 h, fourchette +0.0009 h |
| leaf extents | majora ±0.0050 h wide around ±0.0092 h; minora ±0.0020 h around ±0.0035 h; hood arc r 0.0052 h |
| grid | x ±0.0215 h; y −0.028 h … +0.030 h (bottom lifted if needed); 121 × 161 samples, feathered flush at the rim |

| male parameter | value |
| --- | --- |
| exposed flaccid length | `0.051 h · seed · fat · (1+0.43 e) · (1+0.30 s)` (≈ 9.1 cm at h 1.78, seed mean) |
| buried root | `0.011 h` |
| shaft radius (mid) | `0.0084 h · seed · (1+0.25 e) · (1−0.08 s)` (girth ≈ 9.4 cm at h 1.78) |
| glans length / radius | `0.0138 h` (×1.18 at e=1) / flare 1.14 of shaft at the corona, sulcus −12 %, preputial collar +4.5 % |
| resting direction | 15° forward of vertical at the root → 3° at the tip (erection → 88° / 83°) |
| cross-section | `r·(1 + 0.045 dorsal² − 0.025 ventral²)`, ventral groove −5.5 %, frenulum ridge +4.5 %, twist 0.16·t² rad |
| meatus | sagittal slit: 0.8 × 2.6 mm, recessed 0.9 + 2.2 mm; tinted dark |
| scrotum | rx 0.0148 h, ry 0.0215 h, rz 0.0115 h, centre 0.0330 h below root; left lobe 0.0022 h lower; raphe groove, 2 lobe bulges, rugae ripple 2 % |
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
  * `pelvic_state_controls_are_bounded_and_keep_the_geometry_clean` —
    erection increases forward extent, clamps to 0..=1, reset returns to
    the exact neutral layer; spread/open stays finite and keeps edge count
    and non-degenerate triangles.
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

Last run (worktree, release target dir): 2 lib + 12 integration + 1 doctest
passed. `people_showcase` still builds; `people_bench` was not rerun here.

### Visual proof

```sh
CARGO_TARGET_DIR=/tmp/genny-anatomy-detail-target \
  cargo run --release -p foreplay-people --example pelvic_study -- /tmp/pelvic-proof
```

The example is an owned CPU rasteriser (same style as `people_showcase`); it
sets outfit colours to `skin_albedo()` so the anatomy is visible, draws the
welded skin plus the layer (normals over the full mesh before the view crop)
and clips the side views to the pelvis window (so the arm does not cover
it). The second pass rendered at 960 × 1120 px with 2× supersampling, a
sharper key/fill/rim clay light and a depth-based contact-darkening pass
(no geometry replaced). The third pass renders at **1200 × 1400 px** after the
female grid densification (61×81 → 121×161), so the 1200-wide close-up sees
the denser surface rather than the old 1.2 mm cells. It writes six views (`woman_front`,
`woman_three_quarter`, `woman_side`, `man_front`, `man_three_quarter`,
`man_side`) plus `woman_vulva_closeup`, `woman_vulva_zoom`,
`woman_vulva_base` (layer off), `woman_vulva_layer` (layer only),
`man_side_closeup`, `man_underside` (meatus + scrotum from below) and
`man_glans_closeup`. Captures stay outside the repository; no PNG was
committed.

Observed in the new proof: female outline is organic with no rectangular
rim; the hood arc and glans are separately readable, minora leaves show a
real edge against the vestibule, and the fourchette narrows the fold tips.
The male profile has a defined corona/sulcus, a visible meatal slit from
below, a preputial collar ring and fuller scrotal lobes. Remaining artefacts:
the broad body skin (large MHR triangles re-lit) can show soft facet
shading in three-quarter views — it is a proof-renderer limitation, not
layer geometry; the untextured CPU clay still cannot show skin micro
relief. The proof is not a photoreal render.

### Read-only reference comparison (not committed)

Reference meshes were rendered in headless Blender Workbench to `/tmp`
only (`ref_vulva_front/side/three_quarter.png`, `ref_penis_side/front/
three_quarter.png`, `refresting_vulva_front.png`; see the audit hashes).
The V_and_A file's authored rest state (all shape keys 0, armature
included) is an **extreme spread/stretched** vignette — elongated clitoris,
wide flanking skin wings, exposed anus — not a neutral vulva; the
`Resting` action produces the same shape. It therefore cannot be used as a
1:1 neutral silhouette target. It did confirm the structures to match:
hood + glans, paired labia with a central cleft, fold tips toward the
fourchette, and an anus (ours does not include anus; still a gap). The
penis reference is a ~39 cm horizontal straight shaft with a foreskin and a
wide root fan — stylised, erect-like proportions, not the adult flaccid
mean; it shows the corona/sulcus read and preputial fold worth having, but
its size and straightness were not followed. Side-by-side montage order:
reference first, our proof second; no reference pixels are in the repo.

**Houdini:** not used for this pass. It was available (Houdini 22.0.540
hython), but the work fit the owned CPU rasteriser plus read-only Blender
measurement; no Houdini scene, export or dependency exists.

## Unresolved limits (do not overclaim)

* **No canal**: the vestibule is a recess in the surface; no vaginal or anal
  lumen, no internal tissue, no anus. No internal anatomy from
  `foreplay-anatomy` is changed.
* **Resting shape is still the default**: `PelvicState` gives procedural
  erection/stretch and labial-spread/vestibule-open controls (see Control),
  but no foreskin retraction, arousal physiology, openness shaping beyond
  the described recess widening, or shape-key/rig controls. There is still
  no vaginal/anal canal. The reference tools' rigs were not adopted.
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
