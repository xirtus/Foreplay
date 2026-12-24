# Vulva top mons bar fix — mons-only salvage (2026-12-23), GATE-GREEN

Branch `codex/genny-vulva-bars-salvage` from the green Lane-3 + skin-bed
branch `fead6eff`. Supersedes the red attempt `84fe5b2f`
(`docs/people/genny-vulva-bars-cleanup.md`): its wing reweight (base /
majora / sulcus) was dropped because it moved the introitus depth
(`crotch_front_resurface_gate`: dz +0.71 mm > 0.6 mm budget).

## Change (only `crates/foreplay-people/src/pelvic.rs`)

- **Mons support ends on the registered top rim**:
  `m2 = (dx/0.0165)^2 + ((t - 0.0150)/(VULVA_REG_S[5] - 0.0150))^2`
  (half-height 0.0130 → 0.0049 shape units). `VULVA_REG_S[5]=0.0199` is the
  shape value at grid top (t_row 0.030), so the pad now has its own C1 zero
  at the grid border instead of being chopped at ~10 mm.
- **Mons only uses the narrow rim safety**: at the feather site
  `f*w + mons_lift*(w_mons - w)` with
  `w_mons = smoothstep(0.0,0.02,vv) * (1 - smoothstep(0.985,1.0,vv)) * w_lat`;
  everything else keeps the calibrated old window `w`. (Mons-only reweight:
  rows above vv ~0.55, well clear of the gated clit/minora/depth rows.)
  No other term, anchor, aperture or preset is touched.

## Gate results (release, rebuilt after touch; all pass)

| suite | result |
|---|---|
| `vulva_mesh_measure` | 22/22 pass |
| `vulva_depth_composition_gate` | 3/3 pass |
| `people` | 30/30 pass |
| `pelvic_pose_coupling_gate` | 2/2 pass |
| `perineum_anus_gate` | 8/8 pass |
| `vulva_layer_occlusion_gate` | 3/3 pass |
| `skin_bed_seam_gate` | 1/1 pass |
| `crotch_front_resurface_gate` | **2/2 pass** (no depth regression) |
| `crotch_resurface_gate` | 2/2 pass |

`vulva_review` competing-surface census at this source: layer_compete_1mm=11
(0.0014 %), other_compete_1mm=0 (same as the green base).

## Seam gap (item 3) — no non-gate-breaking route

Not changed here; the earlier `84fe5b2f` investigation stands. The tet mouth
ring is built from dna stature (1.66690) and the perineum aperture ring from
measured rest height (1.66343): ring centres differ 0.026 mm y / 0.162 mm z
(worst pair 0.166 mm). Snapping the bed ring to the tet ring gives 0.0000 mm
seam pairs but `perineum_anus_gate` fails `rim radius 0.00097578 !=
0.0010812297` because it measures each `open_rim` radius from `anus_center`
with a 3 % budget. Moving the tet ring instead means changing
`anal_intro_center`/`crotch::targets` height scaling shared with the depth
landmark helpers and gates; a bridge/skirt ring is blocked by the manifold
gate (boundary edges must equal the boundary|open_rim flags, and the seam
weld only visits the 8 flagged verts). No change was made and no gate was
loosened. Items (1) lower-wing bars and the shelf shading also remain.

## Render

`docs/genny/renders/vulva-bars-before-after/` — `before-*` (7 views, green
source) and `after-vr14-closeup-front.png` rendered from this commit via
`VR_SHOT=vr14-closeup-front vulva_review`. Visual verdict: the flat top
cutoff strip is now a smooth oval pad; lower-wing bars, shelf shading and
the anus seam are unchanged.
