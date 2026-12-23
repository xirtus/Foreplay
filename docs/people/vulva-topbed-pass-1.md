# Vulva dense-bed pass 1 — extend SkinBed over the whole sheet grid

**Mode:** ENGINE R&D. **Branch:** `codex/genny-vulva-top-bed` @ parent `33f1e119`.
Worktree `.../fp-engine/.worktrees/genny-vulva-top-bed`. No push.

## Verdict

The top-sheet zigzag at t≈0.021 is gone. `SkinBed::build`'s coarse in-set
window `|x| < 0.036h, t < 0.028` selected host rows only up to **t = 0.0226**
(block extent t `[-0.0147, 0.0226]`, |x| max 0.0346 h), so the sheet rows
above t≈0.021 (the layer grid goes to t = 0.030) had no dense bed and fell
back to the coarse host fan. Extending the in-set to
`|x| < 0.050h, t < 0.040` makes the patch reach **t = 0.0335, |x| = 0.0493 h**
and covers the whole sheet grid at every x, with margin. No other code changed.

One line: `crates/foreplay-people/src/skin_bed.rs` in `SkinBed::build`
(+ an explanatory comment).

```
-before: q[0].abs() < 0.036 * h && t > -0.016 && t < 0.028
+after:  q[0].abs() < 0.050 * h && t > -0.016 && t < 0.040
```

### What the extension does

| quantity | before | after |
|---|---:|---:|
| in-set bound (t / x) | t<0.028 · x<0.036h | t<0.040 · x<0.050h |
| dense patch t extent | -0.0147 … 0.0226 | -0.0147 … **0.0335** |
| dense patch |x|/h extent | 0.0346 | 0.0493 |
| dense patch vertices | 1897 | 3345 |
| dense patch triangles | 3584 | 6400 |
| hidden host triangles | 56 | 100 |
| TPS samples / max residual | 42 / 0.0000 mm | 69 / 0.0000 mm |

The two fine host rows above the old bound are at t ≈ 0.0245–0.0270 and
0.0323–0.0333 (other columns 0.0190–0.0206 are the old boundary). The new
window includes both row groups and the block boundary still sits on natural
(un-recessed) skin — the existing growth loop's invariant is unchanged, so the
seam contract (boundary vertices un-offset on host edges, zero-offset binds)
is untouched. `skin_bed_seam_gate` stays green.

`surface_z(x,y) → tps(x,y) − dish(x,y)` is now defined over the whole sheet
grid; `locate()` at t = 0.014 … 0.030, x/h = 0, 0.005, 0.010, 0.015, 0.020 is
`o` (hit) everywhere (it was `.` from t = 0.023 before).

### Measured effect (seed-12, 1400² `vr14-closeup-front`, same camera / pose)

Luminance = 0.299R + 0.587G + 0.114B. "column jump" = max over x∈[300,1100] of
|L(x+1) − L(x)| per image row (top-sheet band = image rows 360…420, the
t≈0.021 zigzag rows):

| metric | before | after |
|---|---:|---:|
| max column jump, rows 360–420 | **2.00** | **1.00** |
| mean column jump, rows 360–420 | 1.31 | 1.00 |
| max column jump, rows 340–460 | 2.00 | 1.19 |
| rows (340–460) with jump > 1.2 | 37 | **0** |

Pixel diff (max RGB channel, threshold > 2): **94,046 / 1,960,000** pixels
changed, mean abs channel diff 0.534. Changes are confined to the top band
(rows 50–450, plus the tiny TPS re-fit fringe at 1150–1200);
`closeup-front-diff.png` is the amplified difference map. The measured stdout
table is otherwise identical: only the clitoral-window min n_z moves
0.234→0.233 (neutral) / 0.271→0.270 (open) and one depth row 0.83→0.84 mm.
No aperture / depth / topology measurement changed.

## Probes (16)

| # | probe | result |
|---|---|---|
| 1 | baseline `33f1e119`, closeup-front | zigzag at rows ~380–410, jump up to 2.0 |
| 2 | `BED_DEBUG` print of patch extents | t max 0.0226, x max 0.0346 h; `locate` `.` for t≥0.023 |
| 3 | `BED_DEBUG` host-row dump | next host rows 0.0245–0.0270, 0.0323–0.0333 |
| 4 | **in_set 0.050/0.040 (kept)** | t max 0.0335; `locate` `o` for all t≤0.030, all x probes |
| 5 | layer-only, after, no AO | top sheet smooth, no fan line |
| 6 | layer-only, `VR_NO_ZSHIFT` | bottom full-width band disappears → band is the z-shift table, not the bed |
| 7 | lower-zone cubic blend t<−0.0030 → −0.0022 | pixel change only below the sheet; bottom band jump 15.9→15.9, mean 4.38→4.37 — no gain, reverted |
| 8 | lower-zone cubic blend t<−0.0016 → −0.0010 | bottom band jump 15.9→**18.2**, mean 4.38→4.44 — worse, reverted |
| 9 | gate suite after change (full run) | mesh 17/5 ignored, occlusion 3, perineum 7, people 30, pose 2, seam 1, crotch 2+2, lib 27 — all green |
| 10 | pixel diff before↔after | 94,046 px > 2, mean 0.534 |
| 11 | luminance top-row jumps | table above (max 2.00→1.00, 37→0 rows over 1.2) |
| 12 | TPS fit residual after extension | 69 samples, max residual 0.0000 mm |
| 13 | measured stdout diff | identical except n_z 0.234→0.233 and 0.83→0.84 mm |
| 14 | rim heights (`VR_RIM_DEBUG`) | sheet rim still flush bed within 0.5 mm at j=0; no seam change |
| 15 | perineum gate rerun after revert | `perineum_funnel_is_aligned…` fails with the same 5.029 mm offset on **baseline 33f1e119 without this change** too → pre-existing nondeterministic gate failure, not caused here |
| 16 | `git stash` baseline perineum rerun ×2 | same failure (6/7) → confirmed pre-existing |

## Gates (after kept change, full fresh run)

```
foreplay_people lib     27 passed, 2 ignored
vulva_mesh_measure      17 passed, 5 ignored
vulva_layer_occlusion   3 passed
perineum_anus_gate      7 passed   (full run; later standalone rerun flaked — see probe 15/16, baseline too)
people                  30 passed
pelvic_pose_coupling    2 passed
skin_bed_seam_gate      1 passed
crotch_front_resurface  2 passed
crotch_resurface_gate   2 passed
```

Note: the perineum funnel gate failed identically on the unmodified baseline
(`33f1e119`, stash probe) in a later rerun: `tet anal intro ring centre
[.., 0.8594508, ..] != external anus [.., 0.8544245, ..]` (5.029 mm) — an
existing nondeterministic gate (no env/set_var in the crate). It passed in the
fresh full-suite run of this candidate and is unrelated to `skin_bed.rs`.

## Renders (`docs/people/figures/vulva/topbed1/`)

* `closeup-front-before.png` — baseline `33f1e119` (zigzag visible).
* `closeup-front-after.png` — extended dense bed (zigzag gone).
* `crop-top-before.png` / `crop-top-after.png` — 1000×380 crop of rows 250–630.
* `closeup-front-diff.png` — amplified |after − before| map (top band only).

## Remaining / next

* **Not fixed (optional, reverted):** lower full-width rolled-rim band from
  the `vulva_z_shift` table at t ∈ [−0.0040, −0.0034] remains. Both lower-zone
  C1-cubic blends tried (probe 7/8) left the band jump unchanged or worse, so
  they were reverted; the calibrated fourchette anchor at t=−0.0034 and the
  0.6 mm landmark gate block simply zeroing the z-shift at the rim. Next
  attempt would need a different parameterization (e.g. widen the z-shift
  support downward without changing the knot value), not touched here.
* Broad tonal plates (centre window linear table) still present — the pass-1
  wing C1 fix only covers |x|>2.6 mm; the glans-window hood hem coupling
  (12 SI pairs for whole-field C1) is the blocker.
* Visual acceptance is still NOT met (large skirt, centre plates).
