# Vulva no-hood experiment — remove the closed hood pillow shell (2026-12-23)

**Mode:** ENGINE R&D, visual-geometry experiment on the Lane-3 candidate.
**Branch:** `codex/genny-vulva-nohood` @ `ec8a3bc4` (base).
**Scope:** apply ONLY the independent reviewer's single recommended next change
(`vulva-final-visual-review-2.md`): remove the separate closed hood pillow
shell, keep the same-sheet mound, re-assess the neutral front / zoom, and
re-baseline the hood gate honestly if the cap-free look is better.

## Change

- `crates/foreplay-people/src/pelvic.rs`: deleted the appended closed
  clitoral-hood pillow shell block (176 lines, `NU=32 / NV=22`, `JROOT=30`,
  5.8 mm drop). It was a separate genus-0 closed component (root row + side
  columns zero-thickness, shared top/bottom vertices) sitting on the mound.
  The vulva layer is now **only** the 121x161 height-field sheet (plus the
  collar/throat rings that were already part of the sheet's single component).
- The **pass-3 clitoral-hood lip is kept unchanged** inside the height field
  (`J0=34..J1=62`, `IC=60`, `IHW=12`, `AMP=3.5 mm`, bell-tapered Hann window).
  It is a same-sheet fold: no new vertices, no new boundary loops, no separate
  shell. This is the existing "open-rooted" hood, not a new closed cap.
- `crates/foreplay-people/tests/vulva_mesh_measure.rs`: one gate contract
  rewritten (count unchanged at 22) and one tightened — see "Gate outcome".
  No gate was deleted and no numeric threshold was relaxed.

Layer geometry after: **38,480 triangles** (was 41,420 = 38,480 + 2,940 shell
tris), one edge-connected component, Euler characteristic 0, boundary loops
`[560, 12]` (outer rim + neutral throat ring), 0 non-manifold edges.

## Visual result — BEFORE vs AFTER

Rendered fresh 21 views with the same example, same framing:
`CARGO_TARGET_DIR=$PWD/target cargo run --release -p foreplay-people --example vulva_review -- /tmp/vulva-nohood-final`.

Committed (all `docs/people/figures/vulva/`):

- [before/after clit-zoom crop (same pixel window, left before / right after)](figures/vulva/nohood-before-after-clit-crop.png)
- after: [`nohood-vr14-clit-zoom-front.png`](figures/vulva/nohood-vr14-clit-zoom-front.png), [`nohood-vr14-closeup-front.png`](figures/vulva/nohood-vr14-closeup-front.png), [`nohood-vr14-clit-zoom-under.png`](figures/vulva/nohood-vr14-clit-zoom-under.png), [`nohood-vr14-closeup-three-quarter.png`](figures/vulva/nohood-vr14-closeup-three-quarter.png), [`nohood-vr14-under.png`](figures/vulva/nohood-vr14-under.png), [`nohood-vr14-natural-front.png`](figures/vulva/nohood-vr14-natural-front.png), [`nohood-vr14-open-front.png`](figures/vulva/nohood-vr14-open-front.png), [`nohood-vr14-clit-zoom-lateral.png`](figures/vulva/nohood-vr14-clit-zoom-lateral.png), [`nohood-vr14-low-front.png`](figures/vulva/nohood-vr14-low-front.png)
- before (the review-2 `vr15` set, copied byte-identical for comparison): [`vr15-clit-zoom-front.png`](figures/vulva/vr15-clit-zoom-front.png), [`vr15-closeup-front.png`](figures/vulva/vr15-closeup-front.png), [`vr15-clit-zoom-under.png`](figures/vulva/vr15-clit-zoom-under.png), [`vr15-closeup-three-quarter.png`](figures/vulva/vr15-closeup-three-quarter.png), [`vr15-under.png`](figures/vulva/vr15-under.png), [`vr15-natural-front.png`](figures/vulva/vr15-natural-front.png), [`vr15-open-front.png`](figures/vulva/vr15-open-front.png)

**What improves (real, visible at every view):** the faceted inflated
capsule is gone. Its dotted upper vertex row, its triangulated banding, its
hard cut-out outline and its hover/seam at the root disappear from
`clit-zoom-front`, `closeup-front`, `clit-zoom-three-quarter`,
`clit-zoom-under` and `under`. In the same crop the centre now reads as a
smooth, soft midline mound that is continuous with the sheet; the small
aperture below it is unchanged. This is a material improvement of the
reviewer's defect #1 at exactly the location it named.

**What does NOT improve (still blocks acceptance):**

- defect #2 is unchanged: straight horizontal bars, the bright collar shelf /
  stacked-teeth column, scalloped rim and the flat red-brown disc in the open
  state are all still there (`nohood-vr14-open-front`, `...-low-front`).
  With the pillow gone the bright collar column is now *fully exposed* in the
  three-quarter close-up (it was previously half-hidden behind the pillow).
- defect #3 is unchanged: the isolated smooth mons oval pad with its dark
  under-shadow still reads as a pasted-on pill.
- the under view after removal is cleaner (no capsule underside) but the
  collar/throat fins are more exposed; faceted blocks and the punched-hole
  anus are untouched.

**Verdict: local improvement of #1 — still NO-GO overall.** Removing the
closed cap is the right first step and should be kept; it does not make the
vulva natural. The next defect to attack is #2 (bars / collar shelf), then
#3 (mons blend).

### Additional probe: VR_NO_HOOD=1 (same-sheet lip off as well)

Ran the example with the existing debug flag (no source change):
`VR_NO_HOOD=1 ... /tmp/vulva-nohood-nolip`. Byte-diff of
`vr14-clit-zoom-front.png` vs the final no-shell render: 51,642 pixels differ,
all in y = 0..174 (x 425..774) — i.e. only the top strip above the vulva.
The clitoral centre in the crop is visually identical. So the centred "stacked
mound" that remains after the pillow removal is the glans mound + the collar
rings, not the pass-3 lip; the pass-3 lip only shows as a subtle upper strip.
Removing the lip too is NOT a win and was not kept (z = no change to source).

## Gate outcome

### First run, removal only (no gate edits): **21 / 22 mesh, 1 honest failure**

```
built_mesh_hood_shell_is_a_thin_draped_leaf_with_a_real_underside ... FAILED
  panicked: no closed hood-shell component
vulva_mesh_measure: 21 passed; 1 failed
```

That test literally required a closed non-grid component (the rejected
pillow) to exist, so this is expected and is the *only* mesh failure. All
eight other required suites were re-run at this exact source state and are
green: `vulva_depth_composition_gate` 3/3, `people` 30/30,
`pelvic_pose_coupling_gate` 2/2, `perineum_anus_gate` 8/8,
`vulva_layer_occlusion_gate` 3/3, `skin_bed_seam_gate` 1/1,
`crotch_front_resurface_gate` 2/2, `crotch_resurface_gate` 2/2.

### Re-baselined gate (what was changed and what it now asserts)

`built_mesh_hood_shell_is_a_thin_draped_leaf_with_a_real_underside` (which
asserted a closed shell bbox / hem / front≈back area / root seat) is
**replaced** by
`built_mesh_hood_is_an_open_same_sheet_fold_not_a_closed_pillow`:

- `hood_shell_triangles(g)` is EMPTY — no closed non-grid component;
- topology: **1 component**, **chi = 0**, **boundary loops = 2** (`[560, 12]`),
  0 non-manifold edges — the same-sheet hood adds no boundary loop;
- the sheet still has a real hood overhang over the glans:
  `overhang_metrics`: double-hit **10.31 mm²** (716 samples), projected
  back-facing **10.99 mm²** (166 of 5,678 grid tris, **1.76 %** of the
  626.35 mm² window) — thresholds unchanged (≥8 mm², ≥1 mm²).
- Also tightened `built_mesh_topology_is_a_single_manifold_annulus_with_a_throat_ring`:
  `components == 1` and `chi == 0` unconditionally (it previously allowed a
  second closed genus-0 shell); deleted its dead closed-shell branch.

Result after re-baseline: **vulva_mesh_measure 22/22** (same 22 test names
count), all suites above still green (re-run at the final source).

### The important caveat about the "hood overhang" gate

`built_mesh_clitoral_hood_has_an_overhang` was ALREADY grid-only and its
numbers are **identical** with the shell present or removed: back-facing
10.99 mm² (1.76 %), double-hit 10.18 → 10.31 mm². It never measured the
closed shell at all; it measures the sheet's own overhang (collar/lip). Its
green therefore is not evidence that a hood exists — it is only a loose
lower bound. The new gate's topology/emptiness checks are what actually pin
"no closed pillow".

## Recommendation

1. **Keep the removal** — the closed hood pillow shell is deleted for good;
   no new closed hood. Do not resurrect `hood_shell_triangles`-style geometry.
2. **No new welded hood fold in this timebox**: the same-sheet pass-3 lip is
   retained (already open-rooted, no new boundary loops) and is the minimal
   non-closed hood structure. A free-edge thin fold welded to the mound would
   require splitting sheet triangles and adding a boundary loop; it is a
   separate, riskier change and the centre now looks smooth without it.
3. **Next change** (largest remaining visual defect): the horizontal bars +
   bright collar shelf / scalloped rim / flat open disc (reviewer defect #2);
   then the mons oval blend (#3). Those are what now keep this a NO-GO.
4. Gate ledger: 22 mesh gates before → 22 after (1 contract rewritten from
   "closed shell" to "no closed shell, same-sheet fold overhang"); topology
   gate tightened; all other suites 3/3 / 30/30 / 2/2 / 8/8 / 3/3 / 1/1 / 2/2 / 2/2.

## Reproduction

```bash
cd .worktrees/genny-vulva-nohood
CARGO_TARGET_DIR=$PWD/target cargo run --release -p foreplay-people \
  --example vulva_review -- /tmp/vulva-nohood-final          # 21 views, exit 0
CARGO_TARGET_DIR=$PWD/target cargo test --release -p foreplay-people \
  --test vulva_mesh_measure                                  # 22/22
CARGO_TARGET_DIR=$PWD/target cargo test --release -p foreplay-people \
  --test vulva_depth_composition_gate --test people \
  --test pelvic_pose_coupling_gate --test perineum_anus_gate \
  --test vulva_layer_occlusion_gate --test skin_bed_seam_gate \
  --test crotch_front_resurface_gate --test crotch_resurface_gate  # all green
```

Render SHA-256 (final no-shell): `vr14-clit-zoom-front`
`ebc2af7539d03f99b9fd64def5495ef6377cef112bbc0d9a501e41c4c230ee03`
(1200²); the before review-2 `vr15-clit-zoom-front` is
`7fa5f3fb889c65e075d98faa8bdf0c8ec2ae8d505cc96e259177ddea205d3a33`.
