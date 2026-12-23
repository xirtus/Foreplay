# Posterior perineum bed pass 2 — topology-space bulge, 0 self-intersections

**Date:** 2026-12-23. **Mode:** ENGINE R&D. **Branch:** `codex/genny-vulva-perineum-2`
on `f2d2ab81` (round-5 handoff; signed preset + dense C1 anterior bed).
**Status:** the pass-1 posterior perineum bed (cherry-picked from
`codex/genny-vulva-perineum-bed` @ 2d092b4f) now has **0 internal
self-intersection pairs** (was 57,784 on its base, 115,921 on f2d2ab81) and
its gate is active. **Visual acceptance: not claimed.** Two structural
problems remain and are measured below: a front-gap seam strip still crosses
the kept body (397 pairs) and the sheet folds again when posed (1,521 pairs
at Walk 0.3 s).

## What changed

Pass 1 built every dense vertex's height from a world-space field
`y = TPS(x,z) + w(x,z)·(arc(x,z) − nat) + relief(x,z)`. That is a graph over
the crotch's **(x,z) projection** — but the MHR crotch underside is folded:
39 of the 162-triangle block's 216 interior edges are fold edges in the (x,z)
projection (sum |projected area| 3747.6 mm² vs boundary polygon 3390.6 mm²).
Two topology-distinct sheets therefore got the *same* y at the same (x,z) and
collapsed: 115,921 triangle pairs at f2d2ab81.

The fix keeps the same dense topology/binds (16× barycentric subdivision of
the 162 hidden host triangles, 21,169 verts, 41,472 tris, 54 boundary host
edges / 864 boundary verts, boundary local offset 0, welded pose-exact) but
changes how the bulge is assigned:

1. **No (x,z) re-projection.** Each dense vertex keeps its host barycentric
   (x,z) and only `y` is displaced: `y_i = base_y_i + w_i·(arc(z_i) +
   relief(x_i,z_i) − base_y_i)`. `base_y_i` is the barycentric host height.
2. **Harmonic weight field, not a world-space distance.** `w` solves Laplace
   on the dense triangle graph with Dirichlet `w=0` on the whole welded
   boundary and `w=1` on a pinned central plateau: a 4.0 mm half-width strip
   from just behind the anus to z=42 mm (holds the corrected arc through the
   raphe). 1500 Gauss-Seidel sweeps (max residual <1e-5). The harmonic field
   has no medial-axis ridges (a geodesic-distance ramp gave a 4.93 mm
   pucker-bin span from angular asymmetry), and respects topology.
3. **8 Laplacian relaxation sweeps** on the free vertices (pins/boundary
   held) remove equal-height coincidences at the block's tiny xz fold pairs.
   Without these 24 pairs remain at (x≈16–17 mm, z≈45–46 mm); with them 0.
4. Relief (`perineum_relief`: 5 mm funnel, 1.7 mm pore radius → 3.4 mm
   opening, 10-fold pucker ±0.35 mm, 0.28 mm raphe ridge) is unchanged.
5. Bind locals are recomputed per vertex in its host triangle's rest frame
   after the displacement, so `place()`/`reflow()` are the same contract.

**Pin-width window** (with 8 relax sweeps): half-width 3.0 mm → 0 pairs but
the pore is a 14.77 mm crater (rim falls off the arc, gate fails); 3.5, 4.0,
4.5 mm → **0 pairs, gate passes**; 5.0 → 1,023 pairs; 5.5 → 3,428; 6.0 →
11,569. 4.0 mm is the clean interior of that window and is what is committed.
Pinning the whole disc around the anus instead of the strip gave 13,460
pairs (the disc covers a fold line), so the plateau is the strip only.

## Position vs corrected reference (woman 12, h 1.66343)

| item | y | z |
|---|---|---|
| `crotch::targets[2]` / `anus_center` | **0.8544245** | **−0.0060000** |
| corrected reference (0.5136 H, z −30.9 mm) | 0.85443 | −0.00600 |
| fourchette (`targets[0]`) | 0.8361 | +0.0650 |
| perineal body (`targets[1]`) | 0.8453 | +0.0300 |
| **legacy tet anchor** `(0, y_pubis−0.055 h, z_pubis−0.030 h)` | 0.750294 | +0.021774 |

Anus is **0.000 mm** from the corrected target, +18.3 mm above the
fourchette, 71.0 mm behind it. The legacy tet anchor is untouched and is
**Δy +104.13 mm, Δz −27.77 mm** away: an/quadrant anchors still need moving
in the tet/pelvic contract (not done here, not silently changed). The anus
is still a **closed** 5 mm funnel, not connected to the tet canal.

## Gates (all active, release)

| suite | result |
|---|---|
| `perineum_anus_gate` | **4 passed, 0 failed** (self-intersection gate now active) |
| `people` | 29 passed |
| `vulva_mesh_measure` | 13 passed, 8 ignored |
| `pelvic_pose_coupling_gate` | 2 passed |
| `crotch_front_resurface_gate` | 2 passed |
| `crotch_resurface_gate` | 2 passed |
| `skin_bed_seam_gate` | 1 passed |
| `grip` | 1 passed |
| `--lib` | 17 passed, 2 ignored |

`perineum_anus_gate` now includes the former ignored
`pending_perineum_bed_has_no_self_intersections` as
`perineum_bed_has_no_self_intersections` (0 pairs at rest).

## Remaining blockers (measured)

1. **Front-gap seam crossings.** Bed-vs-retained-body test on the 120 kept
   body triangles in the bed's bbox: **397 crossing pairs**, all at the front
   seam strip z 46–62 mm, y≈0.802–0.808 (the band between the block boundary
   and the anterior bed's hidden-vertex ring; the block still excludes every
   triangle touching an anterior-bed hidden vertex, so a jagged strip of raw
   body is kept there and the lifted front edge cuts it). No crossing exists
   behind z=44 mm. This is the pass-1 "front gap", still open; fixing it
   needs a welded junction with the anterior bed boundary (DIV 8 vs PDIV 16
   sampling mismatch) or a body-lane reshape.
2. **Posed self-intersections.** `place()` at Walk 0.3 s: **1,521 internal
   pairs** (boundary pose error 0.000 mm; rest 0). The harmonic bulge is
   only C0 in pose because the host triangles shear; a rest-clean chart is
   not yet pose-clean. Needs a pose-aware weight (e.g. re-solve w on the
   posed host graph) or adjacency-aware relaxation.
3. Visual: new renders look smoother than pass 1 (no jagged flap), but the
   anus pucker is faint at natural scale and the sheet still reads as a
   long smooth ridge between the thighs, not an accepted perineum.
4. Tet contract: move an0/an1 + quadrant pull groups; open the funnel to a
   real canal.
5. Existing 136 ghost-wide negative-pressure "throat ring" intersections inherit
   from the round-5 candidate (not touched here).

## Probes / approaches (this pass; ≥12 total with pass 1's 17)

1. Baseline at f2d2ab81 after cherry-pick: **115,921** pairs (branch base
   was 57,784 — the new preset changes the crotch heights).
2. Block boundary loop: 54 edges, one closed loop, all degree 2; **not
   star-shaped** in xz about the anus (angle reverses, total −6.10 rad) →
   radial disk-from-boundary chart rejected before coding.
3. xz fold count: 39/216 interior edges fold; folds exist on the midline at
   z −36…45 mm → a pure xz height field cannot be fold-free anywhere in the
   block.
4. Topology-space geodesic-distance bulge (Dijkstra on dense graph,
   `smoothstep(0, d_anus, d)`): **9,988** pairs; pucker-bin span 4.93 mm
   (gate fail) because the distance field is angularly asymmetric
   (81–90 mm at r≈3–6 mm around the anus).
5. Harmonic w, pin = midline strip 3 mm, **no** relaxation: **24** pairs, all
   at (x 16–17, z 44–46) mm; pore crater 14.77 mm → gate fail.
6. Harmonic w, pin = anus disc r<9 mm: **13,460** pairs (covers a fold line).
7. + 8 Laplacian relax sweeps on y (bucket 5): **0 pairs** but crater
   14.77 mm (rim still free).
8. Pin-width sweep 3.0→6.0 mm: table above; **3.5/4.0/4.5 mm = 0 pairs and
   gate passes**; chose **4.0 mm**.
9. Bed-vs-body test: 120 kept body tris in bbox, body-only 525 pairs
   (pre-existing), **397 cross pairs**, all front strip z 46–62 mm.
10. Posed Walk 0.3 s: 1,521 pairs, boundary error 0.000 mm.
11. `Tps` no longer used by the perineum bed (still used by `skin_bed`); the
    pass-1 `Tps` pub(crate) exposure remains harmless.
12. Old rejected pb1 renders viewed (`pb1-anus-*`), and compared with the new
    `pb2-*` set.

## Renders

`docs/people/figures/anus/pb2-anus-under.png`, `pb2-anus-closeup.png`,
`pb2-anus-rear.png`, `pb2-perineum-under.png`, `pb2-natural-under.png`,
`pb2-natural-rear.png`, `pb2-vr14-perineum-under.png`,
`pb2-vr14-perineum-rear.png` (same cameras/lights as pb1/vr14 via
`vulva_review`).

## Reproduce

```
cargo test --release -p foreplay-people --test perineum_anus_gate
cargo run --release -p foreplay-people --example anus_fold_probe
cargo run --release -p foreplay-people --example anus_si_probe
cargo run --release -p foreplay-people --example anus_body_probe
cargo run --release -p foreplay-people --example vulva_review -- /tmp/vr-pb2
```
