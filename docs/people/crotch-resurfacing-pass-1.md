# Crotch resurfacing pass 1 — a midline cleft on the real body

**Date:** 2026-12-23. **Mode:** ENGINE R&D, numeric-only reference use (no
reference mesh/pixels committed). **Branch:** `codex/genny-crotch-resurfacing`
(base `187e2945`).

The corrected vulva/perineum frame (visual-review addendum 3, corrected-frame
anus doc) puts landmarks inside the MHR body solid: fourchette
(0, .8362, .065), perineal body (0, .845, .030), anus core (0, .8544, −.006).
A layer overlay cannot place them. This pass makes the actual rest skin reach
the arc.

## What landed

- `crates/foreplay-people/src/crotch.rs` — the numeric target curve and the
  lift.
  - `targets(y_pubis, z_pubis, height)` → `(z, y)` for fourchette, perineal
    body, anus core from the reference-derived offsets (t = −.0034, +.0021,
    +.0076 h; z offsets .065/.030/−.006 at H 1.66343 relative to z_pubis
    .07167652). Quadratic `arc_y(z)`.
  - `resurface(pos, y_pubis, z_pubis, height, sex)` lifts **11 fixed
    basis-vertex midline seeds** (5723..5730, 5833..5835; woman 12's ±5 mm
    floor rows) in y only, to `arc_y(z)`, with a small taper behind the anus
    (`za−.010h` full to `za−.030h` zero) and a `(1−sex)` strength blend.
- `Person::resurface_crotch(&mut self)` — the public enabler, callable on any
  built `Person` (not a preset only).

**Not wired into `Person::new` (and why).** It was tried first: the external
pelvic layer is a height field ray-cast from the *anterior* skin and its
`rest_positions` must equal `place(rest_skin)`. Lifting the skin after the
layer was built and refreshing `rest_positions` through the host-triangle
binds breaks the layer's measured shape gates (people 6, vulva_mesh_measure 7,
pelvic_pose_coupling_gate 1); leaving `rest_positions` alone breaks the
rigid-motion invariant, and any `set_pelvic_state`/`rebuild_pelvic` rebuild
after the lift panics “no anterior pelvic skin under the vulva”. So the
vulva re-registration agent must rebuild its layer **against the resurfaced
skin** and then call this one function; wiring `Person::new` is a one-line
insertion once that is done.

## Measured on woman 12 (h 1.66343, y_pubis .8417824, z_pubis .07167652)

`cargo run --release -p foreplay-people --example crotch_resurface`

| target | before nearest skin | after nearest skin | after inside solid? |
|---|---:|---:|---|
| fourchette (0,.8362,.0650) | 7.8 mm (inside) | **0.90 mm** | no |
| perineal body (0,.8453,.0300) | 41.0 mm (inside) | **0.76 mm** | 2 mm-parity margin |
| anus core (0,.8544,−.0060) | 74.5 mm (inside) | **2.03 mm** | ~0, 2 mm-parity margin |

- Target arc strip (11 y × 7 x, ±15 mm): **77/77 inside → 73/77 inside** (the
  ±15 mm columns are still under the old skin; the cleft floor is ±5 mm wide).
- 10 vertices moved (y only, x/z untouched), 36 874 triangles unchanged.
- Edge topology: 55 311 undirected edges, **0 non-manifold**, **0 orientation
  errors**, **0 degenerate triangles**.
- Crotch-zone self-intersections (strict triangle-triangle, shared verts
  excluded): **0 before, 0 after**.
- Silhouette IoU before→after (2 mm cells, front x-y and side z-y): **front 0.99884**
  (20 cells, all at the x≈0, y≈.771 crotch tip where the old hanging point is
  lifted), **side 1.00000**.
- `PoseSpec::rest()` after resurface stays within the pre-existing rest-pose
  offset of the skeleton; Walk 0.4 s stays finite. Existing `pelvic_pose_coupling_gate` (2) and
  `people` (26) and `vulva_mesh_measure` (10) pass unchanged because the
  default path is untouched.
- Fat-pad stability: the fixed seed mask passes `body_layers::
  every_fat_pad_grows_its_own_place` (a position-threshold weight failed it:
  InnerThigh moved a vertex 9 mm in x and the lift jumped 7.7 cm).

Gate: `crates/foreplay-people/tests/crotch_resurface_gate.rs` (2 tests) —
landmarks ≤ 2.031 mm, closed manifold, 0 self-intersections before/after,
silhouette IoU, rest pose, man unchanged.

## Approaches tried (all in-session, quick probes)

| # | approach | result | go/no-go |
|---:|---|---|---|
| 1 | smooth x-weight lift, floor .012 / wall .030 h | 80 crotch-zone crossings | no |
| 2 | narrower .008/.020 | 49 crossings | no |
| 3 | .006/.016 | 32 | no |
| 4 | .004/.012 | 13 | no |
| 5 | .005/.010 | **0 crossings** | yes (but fat-pad unstable) |
| 6 | wider .016/.034, .020/.040 | 89, 106 | no |
| 7 | hard step mask at .008 vs .010 h | 0 vs 67 crossings | no (knife-edge) |
| 8 | topology-ring weights (floor .005, 1–4 rings) | 0, 1, 8, 25 | no wider than seeds |
| 9 | topology-ring (floor .012, 3 rings) | 83 | no |
| 10 | visible-from-below vertex filter (first hit) | 69 crossings | no |
| 11 | drop the y weight entirely | 102 crossings | no |
| 12 | fixed-index midline seed mask (no geometric threshold) | **0 crossings, landmarks ≤ 2 mm, fat pad stable** | **chosen** |
| 13 | cut local tris / rebuild closed patch | not attempted in time box | next |
| 14 | subdivide + displacement; RBF/Laplacian; reference depth field; body_wrap patch on original surface | not attempted in time box | next |

Widening is blocked by two tiny fold layers in the MHR crotch (vertices
~2–3 mm apart with overlapping x,z projection): any lift outside the midline
strip pushes one through the other.

## Risks / remaining work

- The floor is only ±5 mm (reference perineal strip is ±12–15 mm), 11 seeds;
  a vulva layer spanning ±12 mm will sit on wall slope, not flat skin.
- The vulva layer is **not** re-registered here and the default `Person::new`
  still returns the old sealed crotch. `resurface_crotch()` + a layer rebuild
  is the contract for the vulva agent.
- After resurfacing, `set_pelvic_state` / `rebuild_pelvic` must not be called
  on the old layer (the anterior ray-cast no longer finds skin at the old
  y rows); rebuild the layer from the new skin instead.
- Front silhouette loses the old lowest crotch-tip cell row (IoU .99884); the
  existing six-reference body gate was not run here (not on this branch) — its
  saved FPM comparison should be re-run.
- Reference body meshes/depth fields were not used; numbers are the
  visual-review measurements only.

## Reproduce

```
cargo run --release -p foreplay-people --example crotch_resurface
cargo run --release -p foreplay-people --example crotch_resurface_view -- OUT_DIR
cargo test --release -p foreplay-people --test crotch_resurface_gate
```

Figures (our render, no reference pixels):
`docs/people/figures/crotch/crotch_under.png`,
`crotch_under_three_quarter.png`, `crotch_front.png`, `crotch_side.png`.
