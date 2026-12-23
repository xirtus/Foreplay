# Posterior perineum bed pass 3 — pose-clean via weight pin, seam count honest

**Date:** 2026-12-23. **Mode:** ENGINE R&D. **Branch:** `codex/genny-vulva-perineum-3`
on `a9ccf747` (perineum-2 HEAD). **Status:** Walk self-intersections are **0**
(was 1,521) and the seam count is re-measured honestly: the old "397" was almost
all a counting artifact; a robust test finds **1** residual crossing. Pucker is
stronger. All active gates pass. Visual acceptance not claimed.

## 1. Posed Walk pairs → 0 (host-weight pin)

`place()` rides one host triangle frame per dense vertex. The MHR crotch blend
gives the underside host triangles 30–90% femur, so at Walk 0.3 s neighbouring
host triangles turn by tens of degrees and the sheet crosses itself (1,521
pairs, boundary error 0.000 mm). This is the same failure the pelvic layer
already had and fixed with `couple_pelvic_skin_weights`.

`Person::couple_perineum_skin_weights()` (new, called in `new`,
`set_pelvic_state`, `rebuild_pelvic`) sets every host vertex the bed binds to
the sacrum (`bones=[sacrum,0,0,0]`, `weights=[1,0,0,0]`). The buried perineum
then rides the pelvis as one piece; the welded boundary ring is unchanged
(local offset 0, 0.000 mm posed error).

| | before | after |
|---|---|---|
| bed internal pairs, rest | 0 | **0** |
| bed internal pairs, Walk 0.3 s | **1,521** | **0** |
| boundary posed error | 0.000 mm | 0.000 mm |

New active gate test: `perineum_bed_has_no_self_intersections_when_posed`
(`perineum_anus_gate` now 5 tests).

## 2. Seam crossings: 397 was a measurement artifact; 13 real → 1

`anus_body_probe`'s f32 `seg_tri` (eps `1e-7`, `det<1e-16`) counted every dense
boundary triangle against the kept body triangle across the shared host edge:
the shared edge is collinear (det ≈ 0 in f32), so the test "found" an
intersection. Its grid also visited the same pair in several cells. The result
was **397** "crossings" that were in fact boundary contact.

`examples/anus_seam_probe.rs` (new) re-counts with f64 positions, a relative
determinant guard (`|det| < 1e-7·|e1||e2||d|` → coplanar / edge-parallel →
skip) and an interior margin, once per pair. With the pass-2 window this gives
**13** true bed-vs-kept-body crossings at rest (and 0 coarse host-vs-body
crossings, i.e. the raw block/body do not intersect).

Window change (in `PerineumBed::build`): front z 67→78 mm, top y 0.865→0.875,
back z −45→−50 mm, half-width 0.022h→0.0144h (~24 mm). This absorbs the large
kept triangles whose remainder overlapped the block.

| | pass 2 | pass 3 |
|---|---|---|
| robust rest crossings | 13 | **1** |
| robust Walk-0.3 crossings (old window, weight-pinned) | 15 | **1** |
| boundary-edge contacts (non-crossing) | 766 | 792 |
| kept body tris in bbox | 120 | 120 |

The remaining crossing is at the lower rear: bed triangle centre
(17.43, 0.65725, −34.43) vs kept body triangle centre (17.16, 0.65029, −30.04)
— a partial-window triangle (one vertex y 0.6363 below the 0.65 window floor).
No gate asserts seam 0 yet because it is not 0.

Things tried and rejected (all measured with the robust counter):

| approach | result |
|---|---|
| include the front strip (drop the anterior-hidden-vertex exclusion) | 378→ still crosses; block absorbs the anterior boundary, not clean |
| include any triangle with *any* vertex in window (dilate) | 44 rest (worse) |
| harmonic-weight zero hold in front (z>45 / 42 / 50 / 55 mm) | 392 / 387 / 383 / 390 (hold does not fix partial-window triangles) |
| hold w=0 everywhere | 391 → the crossings are geometry, not the bulge |
| rear zero-weight holds (−30, −25, −20, −15 mm) | still 2 (at the 2-cross config) |
| width 0.023 / 0.025 h at new window | 3 / 10 (24 mm was the best) |
| ymin 0.635 / 0.630 / 0.620 / 0.600 / 0.580 | 2 / 2 / 2 / 3 / 9 — widening just moves the partial triangle |
| affine-exact host bind (barycentric coefficients) in `place()` | rest 0 but Walk **29,628** (much worse); reverted |

## 3. Pucker stronger

`ANUS_PUCKER_AMPLITUDE` 0.35→0.55 mm → peak-to-peak 0.7→1.1 mm (10 folds).
Gate's same-radius span: **2.698 mm** (threshold 0.5–4.0 mm); rest/Walk SI stay 0.
Still not visually accepted at natural scale.

## 4. Tet anchor

Not moved. `anus_center = (0, 0.8544245, −0.006)` (corrected reference);
legacy tet anchor `(0, 0.750294, 0.021774)` is **Δy +104.13 mm, Δz −27.77 mm**
away. Moving it needs the an0/an1 + quadrant pull groups in the tet/pelvic
contract (other owners) — documented, not changed. The funnel is still closed.

## Gates (release, all active)

| suite | result |
|---|---|
| `perineum_anus_gate` | **5 passed** (new posed-SI test) |
| `people` | 29 passed |
| `vulva_mesh_measure` | 13 passed, 8 ignored |
| `pelvic_pose_coupling_gate` | 2 passed |
| `skin_bed_seam_gate` | 1 passed |
| `crotch_front_resurface_gate` | 2 passed |
| `crotch_resurface_gate` | 2 passed |
| `grip` | 1 passed |
| `--lib` | 17 passed, 2 ignored |

## Reproduce

```
cargo test --release -p foreplay-people --test perineum_anus_gate
cargo run --release -p foreplay-people --example anus_si_probe
cargo run --release -p foreplay-people --example anus_seam_probe
```

## Still open

1. The single residual rest seam crossing (rear/low partial-window triangle).
2. Pucker still faint at natural scale; visual not accepted.
3. Tet anchor unchanged; funnel closed (no canal).
4. The old `anus_body_probe` counter is misleading (f32 boundary contacts +
   grid duplicates) — use `anus_seam_probe` for seam numbers.
