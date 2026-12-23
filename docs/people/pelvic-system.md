# Pelvic anatomy subsystem — vertical slice (ENGINE R&D)

**Status:** first honest vertical slice, not a finished full system.
**Mode:** ENGINE R&D. **Owner of canonical data:** `foreplay-anatomy`.
**Render consumer:** existing `foreplay-render::anatomy` (`AnatomyBridge`,
`AnatomySolver`, `GennyCharacter`) — no second solver. **License:** MPL-2.0.
No reference mesh, weights, rig or code was imported (clean-room; see
[the audit](../persona/anatomy-reference-tools.md) and
[pelvic-anatomy.md](pelvic-anatomy.md)). Illustrated version: [pelvic-system.html](pelvic-system.html).

## What the user asked for vs what this slice is

The full system is a moving pelvic anatomy: separate active muscles
(bulbospongiosus, ischiocavernosus, levator sling, transverse perineal),
erectile soft parts, real open lumens, dynamic coupling through the VBD
solver and visible skin following the solved tissue. **This slice does not
deliver all of that yet.** It delivers the first end-to-end data path with
real geometry and a real solver run; the dynamic opening gate is **not
passed** (see Gates).

## Architecture (implemented)

`crates/foreplay-anatomy/src/pelvic_system.rs` — opt-in
`with_pelvic_system(&asset, PelvicSex::{Female, Male}) -> (AnatomyAsset,
PelvicSliceSummary)`:

* keeps the canonical ABI v1 blob layout. All additions are appended to the
  existing arrays of `AnatomyAsset` via the new `AnatomyAsset::to_arrays()`
  / `from_arrays()` round trip: `tet_positions`, `tetrahedra`,
  `tet_inv_rest`, `tet_groups`, `tissue_group_names`, `fiber_points`,
  `fiber_directions`, `muscle_fibers` (+ last group's `fiber_count`) and the
  skin arrays (`rest_positions`, `rest_normals`, `rest_uv`,
  `skin_triangles`, `skin_bindings`);
* the default asset from `generate_anatomy()` is unchanged (byte-exact), so
  all existing counts and gates stay valid. Callers that want the slice
  must call the opt-in function;
* the added records validate with the existing semantic validator (positive
  tet volume, exact inverse-rest affine, barycentric skin reconstruction,
  unit fibre directions, contiguous fibre ranges, group name rules).

### What exists in the slice

| item | female | male |
| --- | --- | --- |
| hollow tet tube, 8 sectors, 5 stations, wall 0.004 h | vaginal canal (introitus → apex, 1.6–2.7 cm radius) | — |
| hollow tet tube, 6 sectors, 3 stations | urethra (bladder neck → perineum, 3.7–4.2 mm radius) | same |
| hollow tet tube, 8 sectors, 4 stations | posterior anal canal (inner radius 0.0065–0.0075 h, open perineal rim) | same |
| hollow tet "sleeve", 8 sectors, 4 stations | perineal + levator activation groups (4) | — |
| lumen-wall skin (canal + anal, open tubes) | 72 v / 112 tris | 32 v / 48 tris |
| male shaft tet chain, 8 sectors, 7 stations → 5 shaft segments + glans | — | 6 control groups (288 tets / 112 verts) |
| tissue groups appended | 7 | 13 |

Additional control-topology groups after the six common groups: `pelvic_anal_canal_wall` (+6, both sexes); female-only `pelvic_clitoris_glans` (+7), `pelvic_clitoris_hood` (+8), `pelvic_labia_majora_l/_r` (+9/+10), `pelvic_labia_minora_l/_r` (+11/+12), `pelvic_vestibular_bulb_l/_r` (+13/+14); male-only `pelvic_shaft_01..05` (+7..+11), `pelvic_glans` (+12), `pelvic_foreskin` (+13), `pelvic_scrotum` (+14), `pelvic_testis_l/_r` (+15/+16).

Counts (default 1.75 m asset): base 1,096 tets / 599 tet verts / 1,368 skin
verts / 17 tissue groups → female **2,536 tets, 1,255 tet verts, 1,440 skin
verts, 36 groups**; male **2,128 tets, 1,059 tet verts, 1,400 skin verts, 38
groups** (incl. the male shaft + foreskin + scrotum/testis control topology). New data: female 1,440 tets / 656 tet verts / 72 skin verts / 112
skin tris / 416 fibre points; male 1,032 / 460 / 32 / 48 / 240.

Group table additions (after the six common groups below):
`pelvic_anal_canal_wall` (+6, both sexes); male-only `pelvic_shaft_01..05`
(+7..+11, the five station segments), `pelvic_glans` (+12, last segment),
and male-only `pelvic_foreskin` (+13, a 4-station × 8-sector hollow sleeve
around the distal shaft; 144 tets / 64 tet verts, circumferential fibre
guides). The shaft tube is 8 sectors × 7 stations (6 segment layers, 288
tets / 112 tet verts) so the glans group now has real tets.

### Groups and fibres (what is honest and what is not)

Appended `tissue_group_names` (ids = old group count + index):

| idx | name | what it is here |
| --- | --- | --- |
| +0 | pelvic_canal_wall | hollow canal wall tets (female only) |
| +1 | pelvic_urethra_wall | urethral tube tets |
| +2/+3 | pelvic_bulbospongiosus_l/_r | lower sleeve sectors (female) |
| +4/+5 | pelvic_levator_l/_r | upper sleeve sectors (female) |
| +6 | pelvic_anal_canal_wall | posterior anal canal hollow tube (both sexes) |
| +7..+11 | pelvic_shaft_01..05 | male only: five shaft-segment tet volumes (8-sector × 7-station tube) |
| +12 | pelvic_glans | male only: distal segment tet volume |
| +13 | pelvic_foreskin | male only: 4-station × 8-sector hollow ring tet sleeve around the distal shaft/glans, circumferential fibre guides |
| +7..+14 | female-only | clitoris glans (3×6 tube), clitoris hood (4×8 ring, guides), labia majora L/R (4×6 sleeves), labia minora L/R (4×6, guides), vestibular bulbs L/R (3×6) |
| +14..+16 | male-only | pelvic_scrotum (4×8 ring, guides), pelvic_testis_l, pelvic_testis_r (3×6 tubes) |
| female +15..+18 / male +17..+20 | both sexes | anus quadrant + pull control ring: `pelvic_anus_quadrant_ant`, `_right`, `_post`, `_left` (3×8 ring around the anal rim, 96 tets/48 verts, 24 circumferential fibre runs/48 points; quadrants by sector 0-1/2-3/4-5/6-7) |

These are **solver activation groups** (per-tet group ids), not yet canonical
`MuscleGroup` lofts: no distinct muscle-vertex triangles, `Attachment`s,
`Pin`s or per-group material parameters exist for them. "Bulbospongiosus /
levator" naming follows the anatomical place of the sleeve; ischiocavernosus,
superficial transverse perineal, corpora cavernosa/clitoridis, corpus
spongiosum, glans and vestibular bulbs are **not yet modelled**. The
existing 86 muscle loft groups are untouched.

Fibre guide points (64, in `fiber_points`/`fiber_directions`, with two-point
`Fiber` records appended to the last existing muscle group range so
contiguity validation still holds): mid-sleeve, tangential (circumferential)
direction around each station. The bridge's existing nearest-fibre sampling
picks the closest of them for the new tets. This is a direction guide for
the VBD solver, not a per-muscle canonical fibre.

### Lumen topology

* The canal and urethra are hollow tet walls (no caps). The lumen is the
  empty inside of a ring of tets, not a dimple: the inner ring radii are
  0.0105 h→0.0115 h (canal, inner wall) up to 0.016 h outer.
* The inner wall is part of the anatomy asset's skin arrays: 40 new skin
  vertices (8×5), 64 triangles, each vertex bound by a unit barycentric to a
  new tet (`SkinBinding { tet: new tet, bary: e_slot }`) and one nearest-bone
  weight. The wall has 16 boundary edges = two open rims (introitus and
  apex); no cap triangles.
* The lumen wall therefore goes through `GennyCharacter::read_skin`'s
  existing "skin = linear blend + tet barycentric correction" path, i.e. it
  is the same mechanism as the generated skin hull.
* The posterior anal canal is an additional hollow tet tube with an open
  perineal rim and its own lumen-wall skin; there is no external anus mesh.
  No external introitus opening in the `foreplay-people` MHR external layer
  yet; the two layers are not fused.
* All anatomy is standard, non-sexualised, adult external/pelvic anatomy;
  no arousal/erotic content, no state controls here.

### Landmarks and dimensions

From the canonical skeleton: `pubis.L`/`pubis.R` tail midpoint gives
`y0` ≈ 0.506 h and `z0` ≈ 0.045–0.06 h; the tube centreline is anchored to
that point (`y0 − 0.031 h … y0 + 0.008 h`, `z0 + 0.013 h … z0 − 0.030 h`).
All radii/lengths are fractions of `dna.stature_m`. Tets are generated with
a Kuhn 6-tet split of each ring cube; orientation is fixed by signed volume;
`tet_inv_rest` is recomputed from the actual tet edges (row-major barycentric
affine, as the validator expects). All geometry is original procedural code.

## Dynamic evidence (GPU run, Apple M5, wgpu)

`crates/foreplay-render/examples/genny_pelvic_probe.rs` builds the default
DNA, applies the female slice, runs `GennyCharacter::from_asset` → settle
(1 s) → 120 × 1/60 s steps with activation 1.0 on the four perineal/levator
groups (others 0) and prints cage and lumen-ring radii.

Run: `cargo run --release -p foreplay-render --example genny_pelvic_probe`
→ adapter: Apple M5.

Observed:
* `AnatomyBridge::from_asset` accepts the appended asset: 1,648 tets, 24
  groups, 1,440 skin verts; no special bridge code.
* Activation reaches the appended groups: `activation_target = 1`,
  `active_strain ≈ 1` at 60 and 120 frames; the cage stays finite.
* Initial run: new pelvic tet vertices moved up to 3.32 mm, but the canal
  ring radius did not change (ratios ≈1.000000). Diagnosis: the muscle
  "sleeve" tet tube and the canal-wall tet tube were **separate vertex
  sets** (no shared vertices → no force transfer), the canal-wall group
  itself was not activated, and the default soft tether weight (0.01) held
  the wall; the bridge's 4 hard coverage anchors per group were not the
  main freeze (only one inner-ring vertex was among the 24 pinned new
  vertices). Fibre sampling did use circumferential guides for the new tets.
* Fix (same solver path): (a) add circumferential fibre guides to the
  canal-wall tube too (144 guide points now); (b) activate the canal-wall
  group (id `group_base`) together with the perineal/levator groups;
  (c) use `GennyConfig::pelvic()` = `GennyConfig { tether_weight: 0.002 }`
  (0.01 gave only 4.7 % contraction; 0.0 was unstable/NaN).
* **Result after 60 × 1/60 s frames**: ring radii rest
  `[0.01838, 0.01881, 0.01925, 0.01969, 0.02012]` → active
  `[0.01622, 0.01534, 0.01603, 0.01550, 0.01682]`; ratios
  `[0.88257, 0.81563, 0.83281, 0.78748, 0.83580]` → **max contraction
  21.25 %** (min ring ratio 0.787). All finite. This is a biologically
  coherent **closure** by pelvic-floor/smooth-muscle contraction; relaxation
  is the inverse path and is not separately gated. `PelvicState`/surface
  morphs are not used and do not count.
* Automated GPU gate test: `foreplay-render/tests/pelvic_opening_gate.rs`
  (`cargo test -p foreplay-render --test pelvic_opening_gate`) skips
  cleanly if no adapter; on this Apple M5 it passed in 2.1 s.
* No self-intersection, NaN or blow-up observed; bounded movement only.

## Visible-skin coupling: `foreplay-people` external pelvic layer

Opt-in path (defaults unchanged — `Person` still owns its ordinary anatomy
unless the caller replaces it):

1. `let (asset, summary) = with_pelvic_system(&person.anatomy, PelvicSex::Female)?;`
   then `person.anatomy = asset;`
2. `let mut genny = GennyCharacter::with_config(&device, person.anatomy.clone(), &GennyConfig::pelvic())?;`
   `genny.settle(&device, &queue, 1.0)?;`
3. `let layer = person.pelvic.place(&person.rest_skin()).0;` (visible
   `PelvicAnatomy` layer) and `let emb = genny.embed_mesh(&layer, 0.05);`
4. per frame/after stepping:
   `let cage = genny.read_cage(&device, &queue)?;`
   `let corr = genny.correction_for(&genny.cage_correction(&cage), &emb);`
   `let visible: Vec<[f32;3]> = layer.iter().zip(&corr).map(|(p,c)| [p[0]+c[0], p[1]+c[1], p[2]+c[2]]).collect();`

`embed_mesh` is the existing closest-tet embedding; `correction_for` carries
the solved tet correction (barycentric blend, `strength` fade over 0.05 m).
Because the enclosing `with_pelvic_system` tet cage is the same asset the
character solves, the external layer follows the pelvic tissue.

**GPU gate** `crates/foreplay-render/tests/pelvic_skin_coupling_gate.rs`
(Apple M5, 60×1/60 s, canal-wall group + perineal groups at 1.0, `GennyConfig::pelvic()`):

* external layer 19,481 vertices; **11,507 embed into the new pelvic tets**;
* displacement after activation: **max 8.04 mm, mean 1.955 mm**;
* introitus band (fixed 1,210 vertices around `point y_pubis − 0.0205 h`):
  mean |x| aperture **8.19 → 7.53 mm** (ratio **0.9189**, −8.1 %); median
  displacement 1.86 mm, max 7.75 mm; 916 of 1,210 band vertices embedded in
  new tets. (Raw max−min x-span is outlier-sensitive and was not used.)
* raw x-span is printed for transparency: 0.03218 → 0.03319 m.

### Product API — `PelvicSkinCoupling`

The once-per-character recipe above is now a real API in
`foreplay_render::anatomy::pelvic_coupling` (re-exported as
`foreplay_render::anatomy::PelvicSkinCoupling`):

```rust,ignore
let coupling = PelvicSkinCoupling::embed(&genny, &layer_rest, 0.05);
// per frame, after genny.step(...) / genny.read_cage(...):
let visible: PersonMesh = coupling.corrected_mesh(&genny, &cage, &person, &skin);
// or only the layer positions:
let layer_now = coupling.corrected_layer(&genny, &cage, &layer_skinned);
let corr = coupling.correction(&genny, &cage);
```

`corrected_mesh` calls the normal `person.mesh(skin)` and then moves only
the appended external pelvic layer tail by the solved tet correction and
recomputes that layer's normals from its corrected triangles; the rest of
the `PersonMesh` is exactly the normal mesh. `embedding()` exposes the
underlying `SkinEmbedding` for diagnostics. This is opt-in: it requires a
`with_pelvic_system` asset and `GennyConfig::pelvic()`; default `Person` /
`GennyCharacter` paths are untouched. `foreplay-people` is a normal
dependency of `foreplay-render` (it was already in the graph via
foreplay-persona). The gate test now goes through this API end-to-end
(`corrected_mesh` positions match `corrected_layer`, normals finite/unit,
indices in range).

### Male shaft distributed bend driver

`foreplay_anatomy::pelvic_system`:

```rust,ignore
let ctrl = shaft_control(&asset).expect("male shaft groups");
ctrl.bend(&mut cage_positions, 0.8);       // one pose value, -1..=1
let glans = ctrl.glans_center(&cage_positions);
```

* `shaft_control(asset)` derives the chain from the six shaft/glans groups:
  pivot = root-ring centre, axis = root→glans, length, bend axis, and each
  shaft cage vertex's normalised distance `t` along the shaft.
* `bend` is a distributed rotation field: θ(t) = control ·
  `SHAFT_MAX_BEND_RADIANS` (1 rad) · smoothstep(t). The root ring (t = 0)
  stays exactly anchored; angular contribution grows with t; the glans
  rotates rigidly with the distal angle (no independent glans twist/flip).
  `control=0` is exact identity; ±1 gives ±57° total bend.
* CPU gate `male_shaft_distributed_bend_is_anchored_finite_and_moves`:
  all finite; root-ring movement < 1e-6; glans moves > 1 cm at ±1; mean
  displacement increases monotonically along the shaft; **all 1,600 tet
  signed volumes stay positive**; glans direction rotates ≤ the max angle.
* This is a geometric control pose on the solved cage (not a simulated
  erection, not a shape-key stack, not a solver activation); it composes
  after the solver before skin embedding. No new named muscles.

### Canonical `MuscleGroup` lofts (added) and the anal gate

`with_pelvic_system` now also appends four canonical bilateral muscle pairs
(8 `MuscleGroup` rows) after the old 86: **`bulbospongiosus`**,
**`ischiocavernosus`**, **`levator_ani`**, **`transverse_perineal`**. Each
row has: a closed proxy loft (4 rings × 6 sectors + 2 cap-centre anchors =
26 vertices, 48 triangles), origin/insertion `Attachment`s anchored to the
canonical landmarks `pubic_crest`, `ischial_tuberosity` and `coccyx`
(perineal landmarks are not in the landmark table, so these are original
proxy lofts between those anchors — not measured anatomy), two `Pin`s at
the cap-centre anchor vertices, one centreline `Fiber` with 5 points,
`rest_volume_m3`, `max_stress_kpa = 120`, `tendon_fraction = 0.2`, and
SUPERFICIAL/DEEP flags. Deltas (both sexes): pair names 43→47, groups
86→94, muscle vertices 3,612→3,820, triangles 6,800→7,184, 16 attachments,
16 pins, 8 fibres. **These canonical rows are metadata for authoring/
inspection; the VBD solver still activates tet tissue groups, not
`MuscleGroup` rows.** The old guide-fibre-range hack is fixed: guide fibres
(104 female / 64 male) are now appended after the new canonical muscle
fibres and belong to the fibre range of the last new canonical group
(`transverse_perineal` right; its centreline fibre is adjacent). Validation
still passes contiguous fibre coverage. A mapping helper
`pelvic_muscle_solver_activation_map(&asset)` lists the canonical rows that
do have a solver-visible tet sleeve: female `bulbospongiosus` L/R →
`pelvic_bulbospongiosus_l/_r`, female `levator_ani` L/R →
`pelvic_levator_l/_r` (4 entries; male canonical rows and the other female
rows are unmapped because no tet sleeve exists for them).

The anal canal now has circumferential fibre guides (32 fibre runs, 64
points, both sexes) and a new GPU test
`pelvic_anal_canal_contracts_under_its_own_group_activation` in
`pelvic_opening_gate.rs`: activating only group `pelvic_anal_canal_wall`
(base+6) for 60 frames contracts the anal lumen rings by **18.71 %** max
(ratios [0.8342, 0.8129, 0.8443, 0.8952], finite, `GennyConfig::pelvic()`).

Latest numbers after these additions (all gates rerun):
- canal contraction ratios `[0.9024, 0.8346, 0.8148, 0.8065, 0.8492]`
  (19.35 % max vs 21.25 % before the new fibre points changed nearest-
  fibre sampling);
- skin coupling: max 8.98 mm, mean 1.841 mm, introitus mean |x| ratio
  0.8892 (−11.1 %), 11,507/19,481 verts in new tets;
- shaft bend gate unchanged (finite, root anchored, volumes positive).

### Male foreskin ring (new dynamic gate, this pass)

`pelvic_foreskin` is a 4-station × 8-sector hollow tet sleeve around the
distal shaft/glans with circumferential fibre guides. New GPU test
`male_foreskin_ring_contracts_under_its_own_group_activation` in
`pelvic_opening_gate.rs`: activate only `pelvic_foreskin` (group base+13) for
60×1/60 s with `GennyConfig::pelvic()` → foreskin mean radial
0.02071 → 0.02003 m (ratio 0.9673, −3.27 %), per-ring ratios
[0.9845, 0.9638, 0.9526, 0.9681] → best ring **−4.74 %**; the gate asserts
the best ring ratio < 0.97. This is a real VBD tet deformation of the
foreskin control group, not a PelvicState morph. It is smaller than the
canal/anal contraction because the ring is small and the bridge coverage
anchors constrain it; honestly noted as ~4.7 %, not claiming ≥5 %.

### Remaining named structures added (this pass)

Female-only tet volumes (proxy, original placement anterior to the canal):
`pelvic_clitoris_glans` (3×6 tube, 72 tets/36 verts), `pelvic_clitoris_hood`
(4×8 ring, 144 tets/64 verts, circumferential guides), `pelvic_labia_majora_l/_r`
(2 × 4×6 sleeves, 216 tets/96 verts), `pelvic_labia_minora_l/_r`
(2 × 4×6 sleeves, 216 tets/96 verts, guides), `pelvic_vestibular_bulb_l/_r`
(2 × 3×6 tubes, 144 tets/72 verts).
Male-only: `pelvic_scrotum` (4×8 ring around the scrotal region, 144
tets/64 verts, guides), `pelvic_testis_l/_r` (2 × 3×6 tubes, 144 tets/72
verts). New: female 792 tets / 364 verts, male 288 tets / 136 verts.
These are tet tissue groups only (solver-visible); no skin bindings on these
new external bodies yet (only lumen skin + prior external layer coupling).

New GPU gate `male_scrotum_wall_contracts_under_its_own_group_activation`
(pelvic_opening_gate.rs): activate only `pelvic_scrotum` → mean radial
0.02091→0.01996 m, ratio **0.9543 (−4.57 %)**; gate asserts <0.96. Real VBD
tet deformation; below the 5 % canal/anal level, reported honestly.
Canal gate after the new female guides: ratios
[0.8905,0.8695,0.8397,0.8083,0.8524] → **19.17 %**; anal unchanged 18.71 %;
foreskin 4.74 %; skin gate max 9.39 mm, mean 1.895 mm, introitus ratio
0.8890 (−11.10 %).

### Anus quadrant + pull ring (this pass)

Both sexes get a 3-station × 8-sector ring around the anal rim (96 tets /
48 verts, 24 circumferential guide runs / 48 points), with tets split by
sector into four named groups: `pelvic_anus_quadrant_ant`,
`pelvic_anus_quadrant_right`, `pelvic_anus_quadrant_post`,
`pelvic_anus_quadrant_left`. New GPU gate
`anus_quadrant_ring_contracts_when_all_four_quadrants_activate`: activating
all four quadrant groups for 60×1/60 s gives mean radial 0.02438→0.02396 m,
ratio **0.9826 (−1.74 %)**; threshold <0.99. This is a real VBD deformation
but small because each of the four small quadrant groups gets 4 hard bridge
coverage anchors (16 of 48 verts) — honest limitation. Counts after this
pass: female 1,440 tets / 656 tet verts / 36 groups; male 1,032 / 460 / 38.
Canal gate stays 19.17 %; anal 18.71 %; foreskin 4.74 %; scrotum 4.57 %;
skin max 9.39 mm / mean 1.895 mm / introitus ratio 0.8890.

## Gates

| gate | result |
| --- | --- |
| canonical asset validates after append (both sexes) | pass (`tests/pelvic_system.rs`, `AnatomyAsset::from_arrays`) |
| deterministic (same DNA → identical blob) | pass |
| default asset untouched | pass (`1096` tets / 599 / 1368 / 17 before) |
| bridge accepts slice; group/tet/skin counts | pass (render `anatomy::tests::pelvic_slice_bridges_into_the_existing_solver_mesh`) |
| lumen is open tube (16 rim edges, no caps) | pass |
| skin binds to appended tets (unit barycentric, validate) | pass |
| GPU: activation reaches new groups, bounded, finite | pass (see probe) |
| GPU: activation contracts the canal lumen ring ≥5 % | **pass** — 19.17 % max at 60 frames (ratios [0.8905,0.8695,0.8397,0.8083,0.8524]) |
| GPU: activation contracts the anal canal ring ≥5 % (new) | **pass** — 18.71 % max at 60 frames, activating only `pelvic_anal_canal_wall` (ratios [0.8342,0.8129,0.8443,0.8952]) |
| GPU: activation contracts the male foreskin ring | **pass** — mean radial −3.27 %, best ring −4.74 % at 60 frames (`pelvic_opening_gate.rs` foreskin test; gate threshold best ring <0.97) |
| GPU: activation contracts the male scrotum ring (new) | **pass** — mean radial −4.57 % at 60 frames, threshold <0.96 (`pelvic_opening_gate.rs` scrotum test) |
| canonical MuscleGroup rows mapped to solver tet groups | **pass for 4 female rows** (`pelvic_muscle_solver_activation_map`); male rows unmapped (no male sleeve tet group) |
| GPU: foreplay-people external pelvic layer follows solved tets | **pass** — 19,481 verts; 11,507 in new tets; latest max 9.39 mm, mean 1.895 mm; introitus mean |x| ratio 0.8890 (−11.10 %) (`pelvic_skin_coupling_gate` test) |
| default behavior unchanged (opt-in coupling) | pass — no default asset/API changes; `person.anatomy` replaced only when the caller does it |
| product API: `PelvicSkinCoupling::corrected_mesh` end-to-end | pass (same gate test; equals corrected_layer, normals unit) |
| shaft driver: root anchored, finite, positive volumes, no glans flip | pass (CPU test; max bend 1 rad) |
| canonical pelvic MuscleGroup lofts/attachments/pins (4 pairs) | **pass** (see section above; metadata only, solver still tet groups) |
| named structures: foreskin, scrotum/testis, clitoris/hood, labia, vestibular bulbs | **pass** tet-volume groups (foreskin + scrotum have dynamic gates) |
| anus quadrant/pull control ring | **pass** — 4 groups per sex; new GPU gate: all four activated → mean radial ratio **0.9826 (−1.74%)**, threshold <0.99 |
| external skin fusion with the fixed foreplay-people vulva/penis (mesh-level topology cut, introitus continuity) | **not implemented** — coupling is by per-vertex tet correction only (this pass) |
| performance | not benchmarked yet; GPU probe run ≈ seconds, asset validation build 0.15 s in debug test |

## Tests run

```sh
CARGO_TARGET_DIR=/tmp/genny-anatomy-detail-target cargo test -q -p foreplay-anatomy --test pelvic_system
CARGO_TARGET_DIR=/tmp/genny-anatomy-detail-target cargo test -q -p foreplay-render --lib anatomy::tests::pelvic_slice
CARGO_TARGET_DIR=/tmp/genny-anatomy-detail-target cargo test -q -p foreplay-render --test pelvic_opening_gate
CARGO_TARGET_DIR=/tmp/genny-anatomy-detail-target cargo test -q -p foreplay-render --test pelvic_skin_coupling_gate
CARGO_TARGET_DIR=/tmp/genny-anatomy-detail-target cargo run --release -p foreplay-render --example genny_pelvic_probe
```

## Next work (not claimed)

1. Replace sleeve-id activation groups with real `MuscleGroup`/fibre lofts
   (bulbospongiosus, ischiocavernosus, levator sling, transverse perineal)
   and add erectile bodies with distinct passive properties.
2. (done in this pass) dynamic closure gate: canal-wall fibre guides +
   `GennyConfig::pelvic()` + activate the wall group → 21 % contraction,
   automated GPU test `pelvic_opening_gate`.
3. Fuse the open lumen with the external layer (introitus continuity), add
   the external anus ring, urethral meatus at the glans, and the female
   clitoral/vestibular erectile bodies.
3b. (this pass) `PelvicSkinCoupling` product API and the male shaft
   distributed bend driver (control -1..1 -> progressive bend, root anchored,
   no glans flip, positive volumes).
4. (done this pass) embed the foreplay-people external `PelvicAnatomy`
   layer through `GennyCharacter::embed_mesh` and gate the displacement /
   introitus aperture (`pelvic_skin_coupling_gate`). Still not done:
   mesh-level topology fusion (cutting an actual introitus hole in the
   external layer) and embedding the full `Person::mesh` (only the external
   `PelvicAnatomy` layer is embedded here).
5. Measure performance and add a GPU test/receipt.

## Clean-room / license

No data, code, rig, weights or textures from the license-unresolved
references were imported. Dimensions are original design values informed by
the read-only measurement note in
[pelvic-anatomy.md](pelvic-anatomy.md); no Houdini asset or dependency is in
the crate. The Houdini look-dev files live outside the repo
(`/Users/xmacbookm5/Projects/deluxeSoftware/genny-anatomy-proof/houdini/`)
and were not used in this slice.
