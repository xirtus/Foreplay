# Vulva hood shell pass 5 — small separate closed leaf draping the glans

**Date:** 2026-12-23. **Mode:** ENGINE R&D.
**Branch:** `codex/genny-vulva-hood-shell` from `f4930bb9` (composed candidate:
round-9 handoff, visibility/bind fixes, 16 active gates green).
**Files:** `crates/foreplay-people/src/pelvic.rs` (new `hood shell` block),
`crates/foreplay-people/tests/vulva_mesh_measure.rs` (topology gate amended +
one new gate), this doc, `docs/people/figures/vulva/hs1-*.png`.

## Verdict

A **small separate hood shell** now exists over the glans: a closed thin
"pillow" leaf, 10.0 mm wide, rooted along grid row 30 on the upper mound,
bulging out over the glans with a rounded (rolled) hem at **y = 840.20 mm** —
0.42 mm **below** the glans anchor (840.62 mm) and 0.26 mm above the lowest
glans bump vertex. `built_layer_has_no_self_intersections` reads **0**
(shell×shell 0, shell×sheet 0, sheet×sheet 0). `vulva_mesh_measure` is
**17 passed / 0 failed / 5 ignored** (was 16/0/5).

## Geometry (final values after the sweep below)

Parametric surface `mid(u,v)`, u across x ∈ [-5, +5] mm, v from root (0) to
hem (1), for each x:

```
e(u)   = 0.30 + 0.70 * sqrt(1 - u^2)                (rounded-U outline)
y(u,v) = y_root - 5.84 mm * e(u) * v
z(u,v) = z_root(x) + 0.4 mm*e*v + 1.5 mm*e*sin(pi*v) + 0.7 mm*smoothstep(0, .16, v)
```

* `y_root` = sheet row 30 (845.29 mm). `y_hem(centre)` = glans anchor −
  0.30 mm = 840.32 mm (the hem band adds the remaining roundness; measured
  shell min y = 840.20 mm). `z_root(x)` is a **local upper envelope**
  (max over |dx| ≤ 1.6 mm of the row-30 sheet z) — the raw row has
  ±1 mm valleys under the minora crests and intersects the sheet (104
  shell×sheet pairs before the envelope; 0 after).
* Top/bottom = `mid ± 0.5·T(u,v)`, vertical offset, `T0 = 0.4 mm`,
  `T = T0 * cos(pi*u/2)^0.7 * smoothstep(0, .18, v)`. Vertical (not normal)
  thickness keeps both layers graphs over the same (x,y) domain, so they
  cannot cross (normal-offset probe gave 252 shell×shell SI).
* Root row (v=0) and the two lateral columns (u=±1) have T=0 and **share
  vertices** between top and bottom: the shell is a closed genus-0 2-manifold
  (1628 tris, 816 verts, χ=2, 0 boundary edges, nonmanifold 0, winding 0).
* Hem: one extra row `H(u)` beyond the top/bottom hem rows, placed along the
  in-plane tangent by T/2 (rounded rolled lip); the two collapsed corner
  quads are dropped (degenerate), the four corner quads use the opposite
  diagonal (otherwise the shared boundary makes one edge 4-valent).
* Every vertex is `bind_at(...)` from the row-30 grid bind (same host
  triangle frame), anchor and tint copied from the sheet vertex.
* Root row sits 0.05 mm above the sheet (nearest sheet vertex 0.19 mm):
  seated on the mound, no shared vertex with the sheet (see gate change).

Measured shell: bbox x −5.00..+5.00, y 840.20..845.29, z 73.41..80.30 mm.
Front-facing projected area 42.79 mm², **back-facing (n_z<0) 42.79 mm²**
(814 tris) — the underside is the whole lower layer, a real back face
directly below the top layer, not a single-sided fold.

## Gate change — honest, not weaker

`built_mesh_topology_is_a_single_manifold_annulus_with_a_throat_ring`
previously required `components == 1` and `chi == 0`. The sheet still is one
annulus: 2 boundary loops (560 outer grid rim + 42 throat ring), nonmanifold
0, inconsistent winding 0, all previous structural assertions unchanged. The
only change:

* components may now be 1 or 2; with 2, **chi must be 2**;
* the extra component is split out by edge connectivity and must be a
  **closed** manifold (0 boundary edges, χ = 2, genus 0) with all vertices
  appended (`>= NX*NY`), and there must be **exactly one** such component.

No other relaxation. (`built_layer_has_no_self_intersections` unchanged,
still 0 including the shell.)

New gate `built_mesh_hood_shell_is_a_thin_draped_leaf_with_a_real_underside`:
shell width ≤ 0.007 h (10 mm), hem y ≤ glans anchor y (840.20 ≤ 840.62),
back-facing projected area ≥ 1 mm² (42.79), front ≥ back (draped leaf, not a
capsule), root within 0.5 mm of a grid vertex (0.19).

## Metric table (before → after)

| metric | f4930bb9 | pass 5 |
|---|---:|---:|
| topology | 1 comp, [560,42], χ 0 | 2 comp (annulus + closed shell), [560,42], χ 2 |
| nonmanifold / winding | 0 / 0 | 0 / 0 |
| self-intersections | 0 | **0** (shell×shell 0, shell×sheet 0) |
| overhang double-hit (grid) | 19.22 mm² | 19.22 mm² (unchanged) |
| projected back-facing (grid) | 19.15 mm² | 19.15 mm² (unchanged) |
| depth 0/+4/+8/−4 mm | 6.67/4.03/1.34/7.93 | unchanged |
| minora span | 0.0092 h (15.28 mm) | unchanged |
| hood shell back-facing area | — | **42.79 mm² (814 tris)** |
| hood shell hem y | — | 840.20 mm (< anchor 840.62) |

Other active suites: `people` 30, `pelvic_pose_coupling_gate` 2,
`skin_bed_seam_gate` 1, `crotch_front_resurface_gate` 2,
`crotch_resurface_gate` 2 — all pass.

## Probe sweep (14 configs, release, test binary directly; base = final)

| probe | SI | all gates |
|---|---:|---|
| base (drop .3, bulge 1.5, efloor .30, hw 5.0, lift .7) | 0 | pass |
| bulge 1.2 | 13 | FAIL |
| bulge 1.8 / 2.4 | 0 / 0 | pass |
| efloor 0.18 / 0.45 / 0.60 | 0 / 0 / 0 | pass |
| hw 3.5 / 4.2 / 6.0 | 0 / 0 / 0 | pass |
| drop 0.0 / 0.8 | 0 / 0 | pass |
| drop 1.4 | 10 | FAIL |
| lift 0.3 | 14 | FAIL |

Design-phase probes: raw-row root (no envelope) 104 shell×sheet SI; normal
thickness 252 shell×shell SI; same-diagonal bottom 4-valent corner edge
(nonmanifold 1) → opposite diagonal all quads gives 3 shell×shell SI →
matching diagonal except the 4 corner quads → 0. All probes keep the
overhang/depth/minora numbers above (those gates measure the grid only).

## Visual verdict (honest)

Renders (`vulva_review`, same cameras as vr14):

- [hs1-vr14-clit-zoom-front.png](figures/vulva/hs1-vr14-clit-zoom-front.png)
- [hs1-vr14-clit-zoom-three-quarter.png](figures/vulva/hs1-vr14-clit-zoom-three-quarter.png)
- [hs1-vr14-clit-zoom-under.png](figures/vulva/hs1-vr14-clit-zoom-under.png)
- [hs1-vr14-closeup-front.png](figures/vulva/hs1-vr14-closeup-front.png)
- [hs1-vr14-closeup-three-quarter.png](figures/vulva/hs1-vr14-closeup-three-quarter.png)
- [hs1-vr14-under.png](figures/vulva/hs1-vr14-under.png)
- [hs1-vr14-open-front.png](figures/vulva/hs1-vr14-open-front.png)

Compared with baseline (`mn1-vr14-closeup-front.png`) the glans is now
covered by a rounded hood with a visible rolled hem and a genuine underside
visible from below; the front zoom shows a soft rounded-U "bonnet" rather
than the triangular necktie of the first probe (cos outline) or the previous
shelf. It is small (10 mm wide vs the 121x161 sheet), no seams/holes, no SI,
no cat ears. **Caveats:** the hood is fully closed at the front and hides the
glans from straight-on (reference shows part of the glans); it reads as a
smooth rounded cap/bonnet rather than an asymmetric leaf fold, and the hem is
a simple rounded-U. An incremental visual improvement over the
same-sheet-shelf baseline, not a final hood. Next: pull the centre hem 1–2 mm
lower and narrow the hem arc so the glans lower pole peeks out.
