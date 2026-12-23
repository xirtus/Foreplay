# Vulva introitus collar pass 1 — seam-following skirt + planar lift

Branch `codex/genny-vulva-collar` on top of `f2d2ab81`
(signed reference vulva preset + dense C1 skin bed; all active gates green).

## What changed

`crates/foreplay-people/src/pelvic.rs`, the aperture collar/throat block only.

Before: station-0 of the throat was the solver-visible canal **first-ring
circle**: a `FEMALE_CANAL_INNER_INTRO*h` circle around the near-+y canal axis,
i.e. an x–z cross-section at the introitus. After the y-registration its front
half sat at z ≈ .0737 while the cut seam was ≈ .0680, so it rose ~6 mm through
the 1.27 mm-tall slit as the two brown "rabbit-ear" spikes and crossed the
front height-field sheet (269 grid×detail intersections).

Now (same vertex budget + one 42-vertex ring):

1. **collar ring 0** = the snapped seam oval itself (x, y from the actual cut
   boundary), pushed straight back by `skirt = 0.0038 h` (≈6.3 mm at 1.663 m).
   The depth is chosen from the field: just behind the seam the lateral
   introitus valleys drop to z ≈ .06275 (seam ≈ .0680); 0.0038 h puts the
   collar at ≈ .0616, below every adjacent grid triangle. The oval still
   scales with `state_stretch`, so the open aperture keeps its area.
2. **one intermediate planar ellipse** at `y = c0.y + 0.0024 h`:
   `x = seam x`, `z = z0 + 0.5·ap_rx·sinθ`. This lifts the flat x–y seam oval
   to the canal's x–z circle in two stages (y-amplitude flattened while z
   grows; then only parallel-y-plane sections change) instead of a single
   ruled strip that twisted onto itself at the seam tips.
3. **station 1** (deepest / open boundary ring) unchanged: canal inner
   station-1 circle, radially scaled by `0.649·state_stretch`, centre on the
   canal axis.

The deepest-ring alignment contract is intact: centre off canal axis
**0.00000 mm**, 1.058× cut width (≤1.15), 1.050× cut height; seam 42 verts,
10.42 × 1.27 mm. Open state seam 20.204 × 2.408 mm, bbox-area ratio **3.69×**
neutral (vr14 target ≥2). Topology one manifold annulus, boundary loops
[560, 42], 0 inconsistent winding.

## Measured before → after (woman 12, 1.66 m, 60 kg)

| metric | `f2d2ab81` | this commit |
|---|---|---|
| non-adjacent self-intersecting pairs | **275** | **18** |
| — grid × detail | 269 | **0** |
| — detail × detail | 6 | 18 |
| collar/throat back-facing detail tris (XY) | **126 / 252** | **165 / 336** |
| unreferenced vertices | 26 / 19607 | 26 / 19649 |
| detail triangles | 252 (3 rings) | 336 (4 rings) |
| deepest-ring centre off canal axis | 0.0038 mm | 0.0000 mm |
| width × height vs cut | 1.058 × 1.050 | 1.058 × 1.050 |
| open/neutral seam area | 3.69× | 3.69× |

The 18 remaining self-intersections are all detail×detail, in two clusters at
the two sharp seam tips: 9 `q→ring0` × `ring0→mid` and 9 `ring0→mid` ×
`ring0→mid` (the r0→mid strip of the neighbouring tip quad sweeps across the
ring-0 tip edge). No grid crossing remains.

The backface count did not improve. The new intermediate ring adds 84 detail
triangles; the sign split stays ~half (126/252 = 50% → 165/336 = 49%). A
funnel viewed with the front-projected XY normal sign has one wall facing the
viewer and the other away; "0 back-facing detail triangles" looks like a
different topology, not a parameter.

## Gates

- `cargo test -p foreplay-people --test vulva_mesh_measure`:
  **13 passed, 0 failed, 8 ignored** (same as base; no pending gate became
  green, so none was re-enabled).
- `cargo test -p foreplay-people --test people`: **28 passed, 1 failed**
  (`vulva_introitus_is_a_real_cut_aligned_to_the_canal_ring`).
  It requires ≥8 appended vertices exactly on the canal **first-ring circle**
  (`FEMALE_CANAL_INNER_INTRO*h`, centred on `female_canal_intro`) whose mean is
  that exact centre. The new collar deliberately has no vertex on that circle
  any more — that circle *was* the spike. **This active gate pins the old
  geometry and needs a decision** (rewrite to the new contract: seam-following
  collar + deepest ring centred on the canal axis + tet first ring centre, or
  accept the regression and revert this pass).
- `pelvic_pose_coupling_gate`: 2 passed.
- `skin_bed_seam_gate`: 1 passed.
- `crotch_resurface_gate` + `crotch_front_resurface_gate`: 2 + 2 passed.

## Visual (matched rig, `cargo run --release -p foreplay-people --example vulva_review`)

Before: `rpbed2-closeup-front.png` (two brown collar spikes at the introitus).

After (this commit, `collar1-*`):
- `collar1-closeup-front.png` — spikes gone; introitus reads as a thin dark
  slit; no collar geometry above the seam.
- `collar1-under.png` — no protruding collar from underneath; rest of the
  height field unchanged.
- `collar1-open-front.png` — round canal throat seen through the 3.69× open
  aperture, no spikes; opening not shrunk.
- `collar1-closeup-three-quarter.png`, `collar1-open-three-quarter.png` — 3/4.

Remaining visual defects are unchanged: horizontal field creasing, the big
layer skirt, no hood/minora undercut, no external anus.

## Probes tried (>=12), all measured by the same SI counter

Baseline: 275 SI = 269 grid×detail + 6 detail×detail; 126/252 detail
backfaces; ring0 21/42 vertices above the skin, max +5.99 mm.

1. ring0 = seam oval pushed back 0.0015 h (2.5 mm): grid×detail gone,
   detail×detail 158 — the r0→r1 strip twisted at the tips. 410 total.
2. same + planarity: skirt 0.0035 h — still 50 grid crossings in the lateral
   valleys; total 69.
3. skirt 0.0038 h — grid crossings 0; total **18** (best).
4. add planar mid ellipse (above) — 18; topology/gates unchanged.
5. flip the r0→mid quad diagonal — 18 (no change).
6. subdivide the lift into 2/3/4 substeps — 34/33/35 (no gain).
7. mid x-scale 0.82 / 0.90 / 0.95 / 1.00 / 1.02 / 1.05 — 18/22/22/18/19/19.
8. scallop 0 / 0.01 / 0.03 — 18 (not the cause).
9. amp 0.25/0.40/0.50 × mid-y 0.0015/0.0024/0.0030 — min 18, up to 158.
10. amp 0.45..0.60 × mid-y 0.0021..0.0027 — min 14.
11. skirt 0.0036..0.0044 × amp 0.45..0.60 × mid-y 0.0018..0.0027 — no 0,
    nothing below 14.
12. shallow-skirt (0.0015) mid-x / disjoint-embedding probes — no gain.
13. direct seam→canal-ring ruled strip (no mid) — 269 grid×detail + 158
    detail×detail = 410 (the original twist problem).
14. full seam-following skirt only (no mid, skirt 0.0015) — 410.

## Blocker / next steps

1. **Active `people` gate conflict** (see Gates): decide whether to restate
   `vulva_introitus_is_a_real_cut_aligned_to_the_canal_ring` for the
   seam-following collar or revert this pass. Everything else is green.
2. **18 residual detail×detail SIs at the two sharp seam tips.** Likely needs
   local angular refinement (e.g. an 84-vertex mid ring: split each seam edge
   into two, connect 42→84→42) rather than more global parameter tuning; the
   equal-arc seam samples are very coarse at the ellipse tips.
3. **Backfaces (165/336)** unchanged in proportion; needs a different throat
   topology/winding contract (or a restated gate), not a scale tweak.
4. 26 unreferenced cut-away grid verts unchanged.
5. No pending gate became green; `#[ignore]` set is still 8 and its stale
   reason strings were not touched.
