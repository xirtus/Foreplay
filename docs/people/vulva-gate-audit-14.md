# Vulva / pelvic gate audit 14 — independent built-mesh measurements

**Follow-up at pass 19 (merged baseline): see `docs/people/vulva-gate-audit-15.md`.**

**Mode:** ENGINE R&D. **Base:** `bc0261e8` (`codex/genny-gate-audit`).
**Audit commit:** `8dab780a` (this report + the new test suite + the rim-test fix).
**Audited geometry:** pass-12 code (`2602736d`); `crates/foreplay-people/src/pelvic.rs`
is byte-identical to pass 12 at this base except the test fix in this commit.
**No core anatomy was changed.** The only source edit is the stale assertion in
`pelvic::tests::female_rim_is_flush_and_the_male_layer_is_closed`.

This audit was made independently of the implementation. New measurements are
in `crates/foreplay-people/tests/vulva_mesh_measure.rs`; they read the vertices
and triangles `Person::mesh(&Person::rest_skin())` really returns (layer block
located by diffing with `real_genitalia = false`), not
`Person::pelvic.rest_positions` and not the design constants. Anatomy-derived
targets (canal axis, anal group) come from `foreplay-anatomy`.

## Headline — a gate that was already red before the body merge

`cargo test -p foreplay-people --lib female_rim_is_flush_and_the_male_layer_is_closed`
at **bc0261e8** and at **2602736d** fails:

```
assertion `left == right` failed
  left: 618
 right: 560
```

The layer boundary is the 560-vertex 121×161 grid perimeter **plus** the
58-vertex open ring at the end of the two-ring throat lining: 618. The unit test
still asserted the pass-1 count (560) although pass 2 added the cut, the rolled
collar and the throat. So the "People 25/25 green" claim was `tests/people.rs`
only: `cargo test -p foreplay-people` was not green (lib test failed 43 s into
the suite). This is a stale, not a geometric, failure: the same mesh is a clean
connected manifold annulus by our measurements (below).

**Fix (committed):** the assertion is now structural, not a magic count:
- boundary vertices on the grid border must be *exactly* the height-field grid
  perimeter set;
- every boundary vertex has two boundary edges; the non-rim boundary is
  **one** simple closed loop, all of its vertices appended throat vertices;
- the "flush" bind check (`bind.local` < 1 mm) now applies to the **outer rim**
  only — the throat ring is deliberately deep, so applying a flushness bound to
  it was semantically wrong (it would fail a correct mesh once the count was
  fixed);
- the "max 25 mm float" and unit-barycentric checks remain for all vertices.

`cargo test -p foreplay-people --lib` after the fix: **11 passed, 0 failed, 2 ignored**
(9.4 s). `cargo test -p foreplay-people --test people`: **25 passed** (145 s).
`cargo test -p foreplay-anatomy --test pelvic_system`: **4 passed** (0.1 s).

## Gate audit table

| gate | what it actually proves | blind spot |
|---|---|---|
| `pelvic.rs::a_rigid_body_motion_carries_the_whole_layer` | `place()` is equivariant to a rigid rotate-Y + lift (≤0.2 mm) | only rigid transforms; no linear-blend skinning, stretch or weights; no shape |
| `pelvic.rs::female_rim_is_flush_and_the_male_layer_is_closed` | **was** boundary count == 560 (stale; actually 618) and `bind.local` offset < 1 mm for whatever the boundary happened to be | reads the implementation's own `Bind.local`, not distance to host; applies a "flush" bound to the deep throat ring; was failing, so it proved nothing at this base |
| people::`pelvic_anatomy_matches_sex_scales_with_height_and_is_clean_geometry` | counts ≥800/1600, pelvis-relative AABB, finite, no duplicate/degenerate triangles (1e-8 m²), male closed + volume, ratio stable across two heights, Walk normals unit | loose bounds; "boundary >100" for female only; no hole / shape / symmetry / self-intersection; degeneracy threshold sub-mm² |
| people::`pelvic_layer_rides_pose_and_toggles_like_the_hand_layer` | `Person::mesh` really contains the layer block equal to `place()`; toggle removes exactly the appended count and hides `aperture_triangles` body tris; Walk mean motion matches host skin within 20 mm | 20 mm is very loose; mean-motion only; no per-vertex weight check, no area/normal check under pose |
| people::`pelvic_layer_differs_between_seeds_and_body_fat_softens_the_mons` | seed changes rests; fat raises one mons vertex; sex 0.5 → Male, 0.49 → Female | no shape; single vertices; threshold is a constant comparison |
| people::`pelvic_state_controls_are_bounded_and_keep_the_geometry_clean` | clamps, vertex count stable, finite, no degenerate rest triangle, male closed, female boundary count unchanged, `rest_positions` differ after state | **only differences**, no requirement that the aperture or any anatomy changes; passes while `labial_spread/vestibule_open` leave the hole byte-identical |
| people::`vulva_surface_has_meatus_and_reading_labia` | midline dip < −0.25 mm at one row; majora peak column − minora peak column > 6 at one row | the "minora convergence" computation is **dead code** (`let _ = (top, low)`); no minora height, width or projection; no sulcus depth; one fixed row |
| people::`pelvic_layer_rebuilds_after_wrap_like_rest_offsets` | +1.5 mm skin push → layer changes, mean z rises ≥0.4 mm, boundary count and non-degeneracy hold | boundary count equality tolerates re-topology; no pose/weights after wrap; no alignment or coupling after wrap |
| people::`vulva_introitus_is_a_real_cut_aligned_to_the_canal_ring` | a hole exists at 0.3× the hard-coded aperture ellipse (centroid test only, above rim z); outer rim == 560; inner boundary 8..80; first canal ring radius == `FEMALE_CANAL_INNER_INTRO*h`; visible ring on that circle; tet first-ring centre nearby | test re-writes `ap_rx = 0.00315h`, `ap_ry = 0.001995h` instead of reading the source; **not** a ray/no-cap test; allows any inner boundary loop 8..80; does not test the cut centre (a 1.5 mm sideways cut passes — see mutation E); no state test |
| people::`clitoral_complex_and_labia_envelopes_match_the_measured_reference` | arithmetic on the same constants it gates (6.80×13.66‰, minora 5.6‰, majora 15.6‰) | no mesh, no silhouette; target itself is the whole-complex vertex-group bbox, not a hood; passes when the hood term is zero (mutation A) |
| people::`clitoral_relief_envelope_is_measured_from_the_built_mesh` | 11×11 box-mean residual, seed in a fixed window, 4-connected flood >0.00024h; bbox 3.2×12.7‰, aspect 3.93 | neutral only (open collapses to 2.51×5.08‰ and fails its own height gate); window centre and threshold are constants; mixes hood + minora in one component; bbox cannot see a ring vs mound, midline sign, or overhang |
| anatomy::`pelvic_slice_appends_validated_tissue_and_is_deterministic` | exact counts 1440/656/72/112/19 (F) and 1032/460/32/48/21 (M), deterministic serialization, 32 open boundary edges (four 8-edge rims), all edges ≤2, appended skin binds unit bary to appended tets | golden counts are brittle to any addition; "32 boundary edges" is not named by loop; no anatomical shape; alignment to the visible layer is only in the people test |
| anatomy::`male_shaft_distributed_bend_is_anchored_finite_and_moves` | shaft bend: root stays, glans moves >1 cm, progressive mean displacement, positive tet volume, bend angle ≤ max | male only; tet control, no skin; no female equivalent |
| anatomy::`canonical_pelvic_muscle_lofts_are_appended_with_attachments_and_pins` | 8 groups × 26 verts/48 tris, names, origin/insertion attachment + pins, 16 pinned verts, determinism | bookkeeping only; no deformation/activation effect for the new muscles |
| anatomy::`canonical_muscle_rows_map_to_solver_tet_groups_where_they_exist` | 4 female muscle rows map to named tet groups; male map empty; foreskin/glans groups exist | mapping only |
| render::`pelvic_opening_gate` (5 tests) | GPU: canal 5 rings, anal 4 rings, foreskin rings, scrotum, anus quadrants contract (ratios <0.95/0.97/0.96/0.99) after 60–240 steps of group activation | **`return`s silently if no wgpu adapter** (false green in CI); ring radii only, not lumen area/volume; tet cage only, not the external layer; no rest-shape criterion |
| render::`pelvic_skin_coupling_gate` | GPU: embed layer in tets, activation moves it (max >0.5 mm), `corrected_mesh` equals corrected layer + unit normals, mean \|x\| of a fixed skin band shrinks >5 % | skips silently without adapter; a fixed y-band and |x| mean can shrink by any global translation/scale; doesn't check that the aperture stays open or that the shape stays anatomical; one seed |

## Built-mesh measurements on the audited commit (women seed 12, 1.66 m, h = 1.6634305)

Active gates (all pass, `cargo test -p foreplay-people --test vulva_mesh_measure`,
8 passed, 10 ignored, 19 s):

| measurement | value |
|---|---|
| layer block from `Person::mesh` | **19 655** allocated verts, **19 529** used, **126 unreferenced**, 38 440 tris; E 57 969; 1 edge-connected component; χ (used) = 0 |
| boundary / manifold | 618 boundary edges; loops **[560, 58]**; every boundary vertex degree 2; **0** non-manifold edges; **99** interior edges wound inconsistently |
| aperture rim seam (grid verts touching appended collar verts) | 58 verts, **6.29 × 3.99‰** (10.47 × 6.64 mm); centre off canal introitus **0.0000 mm x, 0.0002 mm y** |
| through-hole (canal-axis ray, 57.44 mm tube) | on mesh first hit **230.78 mm** (posterior body); host-only (genitalia off) first hit **0.148 mm** at the introitus |
| deepest throat ring | 58 verts, centre perpendicular to canal axis **0.000 mm**; extents 10.5 × 5.9‰ (= canal station-1 ring) — **1.66× the cut width** |
| rim flush (outer rim → host triangles) | 560 rim verts vs 202 host tris: median **0.178 mm**, max **0.195 mm** (0.00012 h) |
| labia minora, geometry-only ridge | 14 rows, span **4.7‰** (7.84 mm), crest x 3.6‰, peak prominence 2.1‰, crest above medial valley 4.7‰, above lateral sulcus 4.4‰, median FWHM 1.1‰ (1.79 mm) |
| clitoral relief (pass-12 method on render mesh) | **3.2 × 12.7‰** (5.36 × 21.10 mm), aspect 3.93, 144 cells, area 51.8 mm², max residual 1.95‰ |
| bilaterality at rest (grid z mirror) | max **1.65 mm** (row 0 = bottom V-cleft border), mean **0.159 mm**, 260/9660 pairs >0.5 mm; interior-row max 1.35 mm |
| pose (Walk t=0.3) | tri area ratio min **0.216**, p1 .867, median .987, max 1.914; 5 tris <25 %; 7 triangles' vertex normals oppose face normal (3 detail, 4 grid) |
| pose (Run t=0.2) | min **0.080**, p1 .783, median .989, max 2.603; 74 tris <25 %; **75** opposing-normal tris (4 detail, 71 grid at x −19.7..4.9 mm, y .8045...8278 m) |
| external anus / perineum | anal tet group centroid y 0.77927 (37.6‰ below pubis); nearest layer vertex **15.93 mm** (xy); **0** layer verts inside the 6.5 mm anal disc; 1210 layer verts >4 mm below introitus centre (plain height-field sheet, 4.23 mm z span) — **no external anus/perineum** |
| layer self-intersection | **127** non-adjacent intersecting triangle pairs (123 grid↔detail, 4 detail↔detail) at the collar/throat, 1.5 mm spatial hash, 817 890 candidates |
| capsule proxy | 17 capsules, 3 overlap the layer bbox; **every** layer vertex lies inside a coarse pelvis capsule (min signed surface distance −69.2 mm) → the crowd capsule proxy cannot be used as a collision gate |

## Defects found (pending gates; kept `#[ignore]`, they fail with numbers)

1. **99 interior edges have inconsistent winding** — both adjacent triangles
   traverse the edge in the same direction; all are in the 3×58 collar/throat
   strips (vertex ids ≥ grid, triangle ids 38103..38434). `place()` accumulates
   normals by face area, so this also explains part of the face-vs-vertex normal
   disagreement (needs a winding-consistent collar).
2. **127 non-adjacent self-intersecting triangle pairs** at the cut rim: 123
   grid-sheet ↔ collar/throat, 4 collar/throat ↔ collar/throat. (Pairs sharing a
   vertex are excluded.)
3. **126 unreferenced vertices** in the appended layer (the cut-away interior
   height-field vertices remain in `positions`/`normals`/`uvs`/`colors`).
4. **State controls do not open the aperture.** `PelvicState {labial_spread:1,
   vestibule_open:1}` leaves boundary loops `[560, 58]`, seam 10.468×6.637 mm,
   throat ring and `aperture_triangles = 3` byte-identical to neutral; only the
   scalar field moves.
5. **The built clitoral relief gate is neutral-only.** In the same open state
   the measured relief collapses from 0.0032×0.0127 h to **0.0025×0.0051 h**
   (4.17×8.44 mm, aspect 2.02) and would fail its own h > 10‰ gate.
6. **No overhang/undercut and no glans coverage**: the layer is single-valued
   in (x,y) (0 duplicate grid (x,y) after excluding the appended rings); 0 mm²
   front double-hit area in the clit window; 0 % of the 1665 clit-window grid
   triangles are back-facing (visual-review measured 0/1665; reference 33.1 %).
7. **Midline is a trough, not a mound** (visual-review corrected-depth target):
   at t = −7‰ the centre residual is −0.39 mm; the pass-12 centre is lower
   than x = ±4 mm, so the corrected-depth target (midline ≥1.5 mm forward of
   ±4 mm for t∈[−10.8,−1]‰) fails (see pending gate).
8. **Throat flare + back-facing collar**: deepest ring 1.663× cut width (target
   ≤1.15×); 85 of the collar/throat detail triangles face away from the front
   view (target 0; vr14 sampled 36 of 69 one ring).
9. **Minora thin-lip target not met**: geometry ridge length 4.7‰ vs vr14
   8.5–9.6‰ (free edge 2.1‰); the old "5.6‰" was only `2×constant`.
10. **No external anus/perineum**: 0 geometry in the anal disc; the tet anal
    anchor sits 44.9 mm below the layer's bottom row.

Plus, not a shape defect but a gate limitation: pose normal flips grow to 75
triangles in Run; the coarse capsule proxy contains the whole layer.

## Mutation-style probes (scratch worktree `../genny-gate-audit-mut` @ bc0261e8, not committed)

Each probe edited `crates/foreplay-people/src/pelvic.rs` in the scratch
worktree and ran the named gates; the scratch sources were reverted between
probes. `#` = gate failed (detected).

| probe | existing gates | new audit gates |
|---|---|---|
| **A** hood amplitude 0.00185 → 0 | `clitoral_relief_envelope_is_measured_on_the_built_mesh` **fails** (height 0.005075); constants envelope **passes** | built clit relief gate **fails** |
| **B** minora `min_amp = 0` | `vulva_surface_has_meatus_and_reading_labia` **passes**; constants gate **passes**; pass-12 clit relief gate **fails** (width 0.00179) | minora ridge gate **fails** (no ridge) |
| **C** stop cutting the aperture (`inside_ap` disabled) | constructor `Person::new` panics: `introitus aperture did not cut a boundary loop` (pelvic.rs:837) — every gate that builds a person fails; no silent pass | same |
| **D** `LABIA_MINORA_HALF_SPAN_H` 0.0028 → 0.0035 | constants gate **fails** (`minora span 0.007 not near ref 0.0045`); new gate **fails** (measured span 0.0127 h, 36 rows — ridge detection merges) | |
| **E** `ap_cx` 0.0 → 0.0015 (aperture cut shifted 1.5 mm laterally) | `vulva_introitus_is_a_real_cut_aligned_to_the_canal_ring` **passes**; old rim-extent check **passes** | new seam-centre assertion **fails** (dx = 1.5000 mm) |

Take-aways: hood flattening and minora flattening are caught by the pass-12
built relief gate (because the residual component mixes hood/minora/majora), but
not by the labia-specific or constant gates; an aperture cut shifted 1.5 mm off
the canal was caught by **no** existing gate — the new seam-centre check closes
that hole. Sealing the aperture is caught only by an internal builder assertion.

## Visual-review calibrated targets — now pending gates

Aligned with `docs/people/vulva-visual-review-14.md` (vr14):
- `pending_midline_is_the_global_frontmost_ridge` — for t∈[−10.8,−1]‰, midline
  z − max(z at x=±4 mm) ≥ 1.5 mm, and global row max within |x| < 2.5 mm and
  ≥0.7 mm above the ±7 mm shoulder. Current mesh: fails (centre trough).
- `pending_clitoral_hood_has_an_overhang_and_covers_the_glans` — front
  double-hit area ≥8 mm² (clit window, grid only) and ≥20 % back-facing
  clit-window triangles. Current: 0 mm², 0 %.
- `pending_minora_is_a_thin_lip_of_reference_length` — ridge span 8.5–9.6‰,
  free edge 1.1–1.7‰. Current: 4.7‰, 2.1‰.
- `pending_throat_does_not_flare_and_the_collar_has_no_backfaces` — deep ring
  ≤1.15× cut width; 0 collar/throat back-facing. Current: 1.663×, 85.
- `pending_state_controls_open_a_real_aperture` — aperture loop area
  open/neutral ≥2 and neutral width ≤1.5 mm (vr14 says apex-ellipse area ratio
  ≥2). Current: ratio 1.000, width 6.3‰.
- `pending_external_anus_and_perineum_exist` — non-empty external anus group +
  loop + pucker (current: 0 geometry in the anal disc).
- `pending_clitoral_relief_survives_the_open_state` — relief height stays ≥10‰
  in the open state (currently 5.08‰).
- plus the topology defects above: unreferenced vertices, winding, self-intersection.

These are `#[ignore]` so `cargo test -p foreplay-people --test vulva_mesh_measure`
is not a false green: the 10 pending gates are listed as ignored and fail with
measured numbers under `cargo test ... -- --ignored --nocapture`.

## Blind spots to hand to the sculpt agents

- Every shape gate above reads the *pass-12 scalar height field*; none can see
  an overhang, undercut, glans coverage, or a separate shell. A new explicit
  hood/glans shell must bring its own BVH double-hit + back-facing gate
  (vr14 targets above) and be measured through `Person::mesh`, not `place()`.
- `clitoral_complex_and_labia_envelopes_match_the_measured_reference` is a
  tautology (reads the constants it gates) and its 6.5×13.9‰ target is the
  whole complex, not a hood — do not use it as a design target. The built
  relief gate is neutral-only and mixes hood + minora + majora.
- No gate tests what `labial_spread` / `vestibule_open` actually do to the
  loop; the state is a scalar deformation only. Do not report "opening" until
  the aperture loop area responds (vr14 target ≥2×).
- No symmetry, self-intersection, winding or unreferenced-vertex gate existed;
  the new ones expose 126/99/127 defects in pass-12 and should be kept.
- No built-mesh minora measurement existed (only `2×constant`); ours measures
  the geometry ridge (4.7‰) and shows the reference lip is ~2× longer.
- No per-seed / per-height / per-sex shape tests; all shape gates above use
  woman seed 12, 1.66 m, 60 kg. No aperture-state, post-wrap or collision test
  of the external layer. The GPU coupling/opening gates silently `return` when
  no adapter exists (CI = green), and the capsule proxy is too coarse to be a
  collider gate.
- The base commit also had 2 ignored `foreplay-people` lib tests (pre-existing,
  unrelated to this audit).

## Repro

```bash
cd .worktrees/genny-gate-audit
cargo test -p foreplay-people --lib female_rim_is_flush_and_the_male_layer_is_closed
cargo test -p foreplay-people --test vulva_mesh_measure -- --nocapture
cargo test -p foreplay-people --test vulva_mesh_measure -- --ignored --nocapture  # 10 pending, all red on this base
cargo test -p foreplay-people --test people           # 25 passed
cargo test -p foreplay-anatomy --test pelvic_system   # 4 passed
```

## Files

- `crates/foreplay-people/src/pelvic.rs` — structural boundary fix in the rim test only.
- `crates/foreplay-people/tests/vulva_mesh_measure.rs` — new independent built-mesh suite (8 active gates, 10 pending gates).
- this report.
