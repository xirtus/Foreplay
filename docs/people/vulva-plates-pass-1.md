# Vulva broad tonal plates — pass 1: the piecewise-linear z-shift anchor table

**Mode:** ENGINE R&D. **Branch:** `codex/genny-vulva-plates` @ `a40063f3`.
Worktree `.../fp-engine/.worktrees/genny-vulva-plates`. No push.
**Active gates after this pass: 63 pass / 5 pending** — mesh 17, occlusion 3,
perineum 6, people 30, pose 2, seam 1, crotch 2+2 (unchanged pending set).

## Verdict up front

The broad horizontal plates/creases left after the visibility fix are **not**
the signed reference preset, **not** the minora/hood offsets, **not** AO and
**not** the clip/normal interpolation at the layer boundary. They are the
`vulva_z_shift(t_row)` table applied across the full 121-column sheet: it is
**piecewise linear** through five calibrated knots (0 at t=−0.0040,
−1.75 mm at −0.0034, +3.76 at −0.0019, −5.52 at −0.0007, 0 at +0.0006), so
its slope jumps at each knot → four straight horizontal creases spanning the
whole layer (row luminance jumps at y≈904 and y≈937 in the close-up).
Ablating the whole relief field (`VR_NO_FIELD`) leaves those plates in
place; ablating `vulva_z_shift` alone turns the layer into a smooth pillow.

**Kept change (small but real):** in the lateral wings (`|x| > ~4–8 mm`) the
z-shift now follows a C1 cubic through the *same* five knot values
(smoothstep per interval, zero slope at each knot), blended out to the
original linear table for `|x| < 2.6 mm`. Whole-field C1 (all x) removed
the plates completely **but** sagged the sheet ~0.5 mm at the glans window
and produced 12 self-intersections with the closed hood shell hem
(x≈±3 mm, t≈−0.0008). The lateral blend keeps that central window intact
(0 SI) while softening the widest part of the creases:
row-mean luminance is 116→104 and 147→133 at the glans crease (y 904/906),
160→150 and 130→118 at the introitus crease (y 934/936). The result is a
softer, not a flat, sheet; visual acceptance is still NOT met.

## 17 probes (all seed-12, 1400² closeup front, same camera/pose)

Env switches added only for measurement (no production behaviour):
`VR_SHOT=substr` (one shot), `VR_NO_AO`, `VR_FLAT` (face normals) in
`vulva_review`; `VR_NO_PRESET`, `VR_PRESET_SCALE=…`, `VR_NO_MINORA`,
`VR_NO_HOOD`, `VR_NO_BEDDELTA`, `VR_NO_FIELD`, `VR_NO_ZSHIFT`,
`VR_NO_SETTLE` in `pelvic.rs`. They are read once per `female()` build
(no per-vertex getenv).

| # | probe | mean abs diff vs baseline | verdict |
|---|---|---:|---|
| 1 | baseline `compose2-vr14-closeup-front.png` | — | blocky |
| 2 | `VR_NO_AO` | 0.080 | AO is not the cause (20,412 px > 2/255) |
| 3 | `VR_FLAT` | 3.000 | flat shading only adds the expected grid facets |
| 4 | `VR_NO_PRESET` | 0.393 | preset is not the cause |
| 5 | `VR_NO_MINORA` | 0.261 | minora is not the cause |
| 6 | `VR_NO_HOOD` | 0.337 | hood fold is not the cause |
| 7 | `VR_NO_PRESET + VR_NO_MINORA + VR_NO_HOOD` | 0.699 | still blocky |
| 8 | `VR_PRESET_SCALE=0.5` | 0.170 | still blocky |
| 9 | `VR_NO_BEDDELTA` (use coarse host surface) | 4.638 | huge plates → base surface matters |
| 10 | `VR_NO_FIELD` (all relief off) | 4.463 | **same rectangular plates remain** |
| 11 | layer-only + no field + mono + no AO | — | plates remain → pure layer surface |
| 12 | + `VR_NO_ZSHIFT` | — | **plates GONE** → smooth pillow |
| 13 | layer-only + nofield + mono + no AO + whole-field C1 cubic | — | smooth in the dense-bed area; top zigzag remains |
| 14 | whole-field C1 cubic, full scene | 0.324 | smooth; but **SI gate fails: 12 pairs** at hood hem |
| 15 | C1 cubic with `|x|<2.6 mm` kept linear (wing blend) | 0.275 | **kept**; SI 0, all gates green |
| 16 | wing blend layer-only | — | softened creases, dense-bed fan still visible above |
| 17 | `VR_NO_SETTLE` (sanity, same as 12/13 pair) | — | settles are smooth Gaussians, not plate edges |

(mean abs diff column = max RGB channel absolute difference averaged over
1,960,000 px; baseline is the committed compose2 close-up.)

## Mechanism

`vulva_z_shift(t_row)` is a function of one variable only, multiplied by
`shift_w` and added to every grid vertex (`lift = … + vulva_z_shift(t_row)*shift_w + …`).
Because it is x-invariant, a slope discontinuity at a knot is a straight
horizontal luminance edge across the entire 71.5 mm sheet — exactly the
"broad tonal plates". The old table was pinned to five depth anchors; the
new `vulva_z_shift_cubic` keeps **the exact knot values** (so the calibrated
glans/introitus/fourchette anchors and depth-difference gates are unchanged:
depth-profile and midline-window gates subtract two x columns at the same
row, z-shift cancels) and uses the C1 cubic for the lateral wings only.

The extra sag of the full-width C1 was the issue at the hood: the sheet
dropped ~0.5 mm at t≈−0.0005..−0.0008 (x≈±3 mm) and the closed hood shell
hem crossed the sheet (12 non-adjacent SI pairs; triangles around
`(3.18, 840.53, 63.48) mm`, bbox y 840.29..840.65). Restricting the cubic to
`|x|>2.6..4.8 mm` (smoothstep blend on `ax = |x|/h`) leaves the hood/glans
window exactly as before → SI 0.

## Gates (after kept change)

```
vulva_mesh_measure      17 passed, 0 failed, 5 ignored
vulva_layer_occlusion    3 passed
perineum_anus_gate       6 passed
people                  30 passed
pelvic_pose_coupling     2 passed
skin_bed_seam_gate       1 passed
crotch_front_resurface   2 passed
crotch_resurface_gate    2 passed
```
Same 5 pending (unchanged, honest): 26 unreferenced verts, collar backfaces,
legacy external-anus gate, global row max, neutral aperture 10.47×1.23 mm.

## Renders (`docs/people/figures/vulva/plates1/`)

* `closeup-front-before.png`, `closeup-front-after.png` — the kept change.
* `closeup-noao.png`, `closeup-flat.png`, `closeup-nopreset.png`,
  `closeup-noextras.png`, `closeup-nofield.png`, `closeup-nobeddelta.png`.
* `layer-only-nofield-mono.png` (plates), `layer-only-nofield-mono-nozshift.png`
  (smooth), `layer-only-nofield-mono-c1.png` (whole-field C1, 12 SI),
  `layer-only-after.png`.

## Remaining / next

* After the wing blend a top-of-sheet band still shows the coarse-host
  fan: `VR_NO_ZSHIFT` does not remove the zigzag line at t≈0.021 and
  `VR_NO_BEDDELTA` shows the same fan everywhere → the top of the layer lies
  beyond the dense skin-bed patch (`SkinBed::build` in-set bound t<0.028 on
  coarse host vertices; the actual patched triangle boundary sits lower).
  Extending the dense bed to cover the full layer grid is the next real fix.
* A full-width C1 (or any smoother table) needs the hood shell hem / glans
  window reconciled first (the 12 SI pairs show the coupling).
* The lower "skirt" (rolled rim/throat skirt, bottom band) is separate
  geometry, not addressed here; neutral aperture is still 10.47×1.23 mm.
* No visual acceptance claimed.
