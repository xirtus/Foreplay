# Posterior perineum bed — external anus + raphe, pass 1 (WIP, not accepted)

**Date:** 2026-12-23. **Mode:** ENGINE R&D. **Branch:** `codex/genny-vulva-perineum-bed`
on `63937166` (round-4 handoff: reference vulva preset + dense C1 anterior bed).
**Status:** first working geometry slice, gates green on the active set, a
pending self-intersection gate fails. Visuals are NOT accepted (see below).

## What was added

`crates/foreplay-people/src/perineum_bed.rs` — a **posterior/underside**
counterpart of `skin_bed.rs` (not a front height field: this is `y(x, z)`):

- Replaces a contiguous block of actual crotch-body triangles with a
  `PDIV = 16` barycentric subdivision: **162 hidden host triangles → 21169
  dense vertices / 41472 triangles**, boundary **864 vertices**,
  **54 seam hosts**. Every dense vertex keeps a host bind (host triangle +
  barycentric anchor + rest-frame local offset) — the same contract as the
  anterior bed / pelvic layer. Boundary vertices have `local == 0`, a zero
  barycentric coordinate, and lie exactly on the (posed) host edge → welded,
  skin-anchored colour/UV, no pale sheet, no seam.
- The dense height is `TPS(natural skin)` plus an analytic bulge to the
  corrected perineal arc (`crotch::arc_y`: fourchette → perineal body →
  anus), weighted by a smooth distance to the block boundary, then the
  anus/raphe relief. At the midline the sheet sits on the arc to within
  0.3 mm from the anus back to z 0.043 (see caveat below).
- **Anus** at the corrected reference arc: centre
  `(0, 0.8544245, −0.006000012)` = `(0, y_pubis + 0.0076 h, z_pubis − 0.0777)`
  — exactly the `crotch::targets()[2]` point (0.000 mm offset). On the
  midline; 18.3 mm above the fourchette, 71.0 mm behind it (81 mm behind
  the glans in the reference frame).
  - funnel: **5.0 mm deep**, flat-bottom pore radius 1.7 mm (≈3.4 mm
    opening), rim 5.2 mm; radial pucker: 10 folds, 0.35 mm amplitude.
  - measured on the built patch: pore floor − rim mean = **4.29 mm**;
    angular span in radius bins 1.6–3.4 mm = **1.02 mm** (target ≥ 0.5 mm);
    12/12 angular sectors populated; 80+ annulus vertices.
  - This is a **closed funnel depression**, not an open hole; it is not
    connected to the (misplaced) tet anal canal.
- **Perineal raphe**: a 0.28 mm high, 0.75 mm half-width midline ridge from
  the anus forward to the front of the patch; the midline sits 0.14–0.27
  mm below the arc, the flank at |x| 1.4–3 mm is within 0.05 mm of it.
- The block excludes every vertex of the anterior bed's hidden triangles,
  so the two dense patches never hide the same triangle or share a dense
  vertex. The perineum block also never hides a vulva aperture triangle.
- `Person`: `perineum_bed: Option<PerineumBed>`; built after the anterior
  bed (women only); reflowed in `rebuild_pelvic` / `add_rest_offsets`;
  appended to `Person::mesh` (hidden body tris, welded boundary normals,
  anchor colours/UV, source anchors). LOD toggle (`real_genitalia=false`)
  removes it with the rest.

### Corrected-frame vs the old tet anchor (needed contract change)

The external pore is NOT at the old tet anal anchor. Measured:
- old anchor `(0, y_pubis − 0.055 h, z_pubis − 0.030 h)` =
  `(0, 0.750294, +0.021774)`
- corrected external anus `(0, 0.854425, −0.006000)`
- **delta: Δy = +104.13 mm, Δz = −27.77 mm** (10.4 cm up, 2.8 cm back).
`foreplay-anatomy/src/pelvic_system.rs:631` still has
`an0 = [0, y0 − 0.055 h, z0 − 0.030 h]` and `an1 = [0, y0 − 0.020 h, z0 − 0.010 h]`
(the 4-station hollow tube + quadrant sleeve). To connect the external pore
to a real canal the tet contract must move the anal intro ring to
`(0, y0 + 0.0076 h, z0 − 0.0777)` and re-aim the stations along the canal
axis (y up/forward-to-back); the quadrant pull groups follow `an0/an1`.
The old pending gate `vulva_mesh_measure::pending_external_anus_and_perineum_exist`
is anchored to that tet centroid (old anchor) and still expects vertices in
`layer_pos`; it cannot pass with the corrected external anus and stays
`#[ignore]` (not weakened). The new gate is the real one.

### Pre-existing latent bug fixed on the way

`Person::mesh` filtered `self.seam.indices` by zipping against a `hidden`
vector indexed by **Basis** triangle index. The seam triangle order is NOT
the basis triangle order past triangle ~17254 (verified: seam tri 17254's
source ids are basis triangle 22396). Hiding was therefore wrong for any
hidden triangle up to now lying past that point (the new perineum block does
up to 33041). `Person::mesh` now maps each seam triangle to its basis
triangle through its sorted source-id triple and tests `hidden` there;
`tests/people.rs`'s index-order assertion was updated the same way.
(All previous hidden sets — anterior bed max 15721, aperture max 15633 —
were below the first re-ordered block, which is why it never showed.)

## Gates (release, after the fix)

| suite | result |
|---|---|
| `people` | **29 passed, 0 failed** |
| `vulva_mesh_measure` | **12 passed, 9 ignored** |
| `pelvic_pose_coupling_gate` | 2 passed |
| `crotch_front_resurface_gate` | 2 passed |
| `crotch_resurface_gate` | 2 passed |
| `skin_bed_seam_gate` | 1 passed |
| **`perineum_anus_gate` (new)** | **3 passed, 1 ignored** |
| `grip` | 1 passed |
| `--lib` | 17 passed, 2 ignored |

New gate (`crates/foreplay-people/tests/perineum_anus_gate.rs`):
- `perineum_bed_is_welded_disjoint_and_pose_exact` — disjoint hidden triangles,
  no shared vertices with anterior bed, boundary local-0/bary-on-edge both
  rest & Walk 0.3 s, kept body triangle across each boundary edge.
- `perineum_anus_is_on_the_corrected_arc_with_pore_pucker_and_raphe` — anus
  centre = reference target within 0.5 mm, above fourchette by >15 mm,
  65–80 mm behind it, >80 mm from the legacy anchor; ring 12/12 sectors;
  pore depth 2–12 mm; pucker span >0.5 mm; midline arc error <0.8 mm;
  raphe ridge and narrow flank.
- `perineum_bed_is_a_closed_welded_manifold_patch` — no non-manifold edges,
  unique directed edges, boundary edges ↔ boundary flags, one component, no
  zero-area triangles.
- **`pending_perineum_bed_has_no_self_intersections` [ignore] — 57784
  triangle pairs (11535 within 12 mm of the anus). BLOCKER.** Root cause: the
  block still contains near-vertical crotch-wall triangles whose (x,z)
  projections fold, so the y(x,z) sheet crosses itself. Restricting the block
  to consistently-wound (positive xz area) triangles did not remove them
  (18156 pairs) and dropped the anus off the arc (pore floor 0.820 vs
  0.854); reverted. A clean chart (project along a better plane / proper
  parametrisation) or a body-lane reshape is needed.

## Renders (`docs/people/figures/anus/`)

`pb1-anus-rear.png`, `pb1-anus-under.png`, `pb1-anus-closeup.png`,
`pb1-perineum-under.png`, `pb1-natural-under.png`, `pb1-natural-rear.png`,
plus `vr14-perineum-rear/under.png` re-aimed at the corrected anus.

**Visual verdict: not accepted.** From below the perineal sheet reads as a
narrow dark flap/valley between the thighs with a dark slit; the
self-intersections and the coarse folded walls around it show as harsh
facets; there is no readable round pucker in the natural-scale view. (The
patch-only red debug render confirmed the sheet + funnel exist; it is not
a convincing anus.) The pale floating apron is gone (skin-anchored welded
patch), but the surface around it is not continuous/clean enough.

## Known gaps / next

1. **Self-intersections** (see gate) — hard blocker. Need a valid chart or
   body-lane crotch reshape so the arcs' y(x,z) is single-valued.
2. **Front dip**: the block boundary is the ring around the anterior bed's
   hidden vertices; at its front edge (z ≈ 0.056, y ≈ 0.80) the sheet fades
   from the arc down to natural skin, so the midline dips to ~0.80 between
   z 0.043 and 0.056 before the fourchette (0.837 at z 0.065). The raphe is
   therefore continuous from the anus only to z≈0.043, not to the
   fourchette. Need the block boundary (or the anterior bed seam) to meet
   near the fourchette.
3. **Tet contract**: move the anal canal anchor (+104.13 mm y, −27.77 mm z)
   and ring; then optionally open a real pore through the funnel floor to
   the canal. Today the anus is a closed 5 mm funnel.
4. Visual acceptance; pucker measurement is only ~1.0 mm span (design 0.7
   mm p-p; the residual includes the boundary weight, so the gate threshold
   is 0.5 mm, not the design value).
5. Pore centre has no vertex exactly at r<0.6 mm (3 within 1.4 mm) — the
   16× subdivision of a ~25 mm host edge gives ~1.5 mm spacing here.

## Probes / approaches tried (≥12)

1. Raw MHR underside probe (no lift): anus target 74 mm inside the solid,
   underside y = 0.775 at z −0.006 (body is 79 mm low).
2. `resurface_crotch` (11 midline seeds lifted): underside reaches arc, but
   it creates a 5 mm-wide fin with 12 cm cliffs; also drives `rebuild_pelvic`
   to shift y_pubis +1.9 mm (grid bottom misses), breaking vulva anchors.
   Rejected; not called.
3. Block A (`|x|<0.018h, z −0.04..0.067, y 0.70..0.865`): 128 tris, 42
   boundary; overlapped 10 anterior-bed tris → rejected.
4. Block B (narrower): 97 tris, still touched anterior verts.
5. Block C (wider): 184 tris, boundary x ±31 mm, y down to 0.657.
6. Block D (exclude anterior-hidden vertices): 106 tris, 40 boundary — clean
   disjointness, but boundary too close to the anus (arc only ±3 mm).
7. Block C-minus-anterior-vertices (current): 162 tris (hidden 106→162),
   wider arc sheet.
8. TPS fitted directly to mixed boundary/arc targets: 28.5 mm overshoot at
   the midline (catastrophic oscillation) → rejected.
9. TPS of natural skin + distance-weighted analytic arc bulge: arc matches
   on the midline (current).
10. Hard min-distance weight → crease on the medial axis (dark trough);
    replaced with log-sum-exp smooth-min (K = 1.5 mm).
11. `d_rise` 12.5 mm → arc reached only ±4 mm from the midline; 6 mm →
    ±8 mm sheet (current). 2.5 mm tried conceptually, steep.
12. Front-anisotropic fade (`d_rise` 12.5→1.5 mm over z 0.03..0.05): moves
    the dip into a short 2 cm wall; still dips (gap #2).
13. PDIV 8 → 16 (21169 verts) to resolve the pore/pucker; still ~1.5 mm
    spacing at the anus.
14. Restrict block to positive-xz triangles (kill fold): 139 tris, no
    self-intersection reduction (18156), anus falls 34 mm low → reverted.
15. Self-intersection detector calibrated: anterior skin bed = 0 pairs;
    perineum = 57784 pairs. (Detector is not the problem.)
16. Seam-order fix for hiding (see latent bug): basis-index vs seam-index
    misalignment found at triangle 17254.
17. Camera attempts: rear horizontal (edge-on sliver), rear−35°, under
    from 160/−55 (thighs block), straight below 0/−84 (sheet visible,
    dark), perineum-only red debug render (sheet exists).
