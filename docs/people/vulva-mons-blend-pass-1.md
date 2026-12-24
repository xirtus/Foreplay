# Vulva mons blend — pass 1 (2026-12-23)

**Mode:** ENGINE R&D, visual-geometry pass on the gate-green no-hood candidate.
**Branch:** `codex/genny-vulva-mons-blend` @ base `2ff37a28` (Lane-3 candidate
after closed hood pillow removal).
**Reviewed defect:** `vulva-final-visual-review-2.md` #3 — the mons "fix" is an
isolated giant oval pad with a hard rim and deep dark under-shadow, separated
from the vulva by plain skin (close-up / three-quarter / low-front / natural).

## Change (only `crates/foreplay-people/src/pelvic.rs`, mons term)

Before (`pelvic.rs`, mons block):

```rust
let m2 = (dx / 0.0165).powi(2) + ((t - 0.0080) / 0.0085).powi(2);
let mons = if m2 < 1.0 { (1.0 - m2).powi(2) } else { 0.0 };
f += (0.0008 + 0.011 * bf) * mons;
```

After:

```rust
let mrx2 = (dx / 0.0205).powi(2);
let mty = (t - 0.0085) / if t >= 0.0085 { 0.0170 } else { 0.0075 };
let mr = (mrx2 + mty * mty).sqrt();
let mons = if mr < 1.0 {
    let q = mr * mr * mr * (mr * (mr * 6.0 - 15.0) + 10.0); // smootherstep
    1.0 - q
} else { 0.0 };
f += (0.0005 + 0.0052 * bf) * mons;
```

What each change does to the pasted-on-pill read:

1. **Peak halved** (bf .28: 0.00388 h = 6.4 mm → 0.00196 h = 3.25 mm at
   h 1.66 m) — the tall pad that threw the crescent under-shadow is gone.
2. **Wider lateral support** 0.0165 h → 0.0205 h (54 → 68 mm full width),
   staying inside the untouched lateral grid feather (residual < 0.03 mm at
   the feather start, so the feather never chops it).
3. **Vertically asymmetric, merged into the cushion**: the support now starts
   at `t = 0.0010` (inside the soft-tissue leaf cushion, not a closed lower
   rim on plain skin), crests at `t = 0.0085`, and fades out over a long
   upper flank to `t = 0.0255` toward the belly (was a closed oval ending at
   `t = 0.0165`). No zero-support gap between mound and cushion.
4. **C2 window (quintic smootherstep on r)** replaces `(1-m2)^2`: value,
   first and second derivative all reach zero at the rim, removing the
   curvature jump that drew the hard outline. Supports stay compact, so the
   field is still exactly zero below `t = 0.0010` (all calibrated anchors and
   the clitoral depth-profile rows are unchanged) and the patch rim stays
   flush with the host skin.
5. Body-fat scaling kept but reduced (`0.0005 + 0.0052 bf` vs
   `0.0008 + 0.011 bf`), so a heavier body still gets a fuller mound.

No gate was touched. No anchor, preset, cushion, labia, hood or topology code
was touched.

## Probes (env hooks, compiled out afterwards)

Temporary `VR_MONS_*` env hooks reproduced: scale 1.0 (baked), scale 0.70
(flatter), and a wider/shorter variant (rx .0215 / tc .0088 / hi .0165 @
scale .85). All three removed the oval read; the baked scale 1.0 was kept
because 0.70 lost the gentle pubic fullness and read almost flush. 3 full
21-view renders + 1 final baked re-render (checksum identical to the probe
render: closeup-front SHA-256 `597cb238…a492`). No other probe knobs.

## Gates at the baked commit (release, all measured, shared target)

| suite | result |
|---|---|
| `vulva_mesh_measure` | **22 passed / 0 failed** |
| `vulva_depth_composition_gate` | **3 / 3** |
| `people` | **30 / 30** |
| `pelvic_pose_coupling_gate` | **2 / 2** |
| `perineum_anus_gate` | **8 / 8** |
| `vulva_layer_occlusion_gate` | **3 / 3** |
| `skin_bed_seam_gate` | **1 / 1** |
| `crotch_front_resurface_gate` | **2 / 2** |
| `crotch_resurface_gate` | **2 / 2** |

All nine suites were rebuilt from the baked source after removing the probe
hooks and run from the resulting binaries.

## Renders (all `docs/people/figures/vulva/`)

After (fresh at baked HEAD, 21 views, `vulva_review`):
[`monsblend-vr14-closeup-front`](figures/vulva/monsblend-vr14-closeup-front.png),
[`monsblend-vr14-closeup-three-quarter`](figures/vulva/monsblend-vr14-closeup-three-quarter.png),
[`monsblend-vr14-low-front`](figures/vulva/monsblend-vr14-low-front.png),
[`monsblend-vr14-natural-front`](figures/vulva/monsblend-vr14-natural-front.png),
[`monsblend-vr14-clit-zoom-front`](figures/vulva/monsblend-vr14-clit-zoom-front.png),
[`monsblend-vr14-under`](figures/vulva/monsblend-vr14-under.png).

Before: the committed `nohood-vr14-*` set at base `2ff37a28` (same framing,
same example), e.g.
[`nohood-vr14-closeup-front`](figures/vulva/nohood-vr14-closeup-front.png),
[`nohood-vr14-closeup-three-quarter`](figures/vulva/nohood-vr14-closeup-three-quarter.png),
[`nohood-vr14-low-front`](figures/vulva/nohood-vr14-low-front.png),
[`nohood-vr14-natural-front`](figures/vulva/nohood-vr14-natural-front.png).

## Visual verdict (own review of before/after)

- **Close-up front:** the large bright oval with its hard edge and deep dark
  crescent is gone. The upper third is now a low, broad, soft swelling whose
  shading fades into the belly and whose lower flank continues into the
  cushion — no visible closed rim and no pasted-pill shadow.
- **Close-up three-quarter:** same; the oval outline that was the top
  landmark is now a gentle fullness, continuous with the surrounding skin.
- **Low-front / natural-front (1000 px):** the single most conspicuous oval
  above the vulva is no longer distinguishable; the mons reads as soft
  anterior fullness. Framing / silhouette otherwise unchanged.
- **Not changed:** defect #1 centre mound/collar/teeth, defect #2 bars/shelf,
  punched-hole anus, blotchy host-triangle blocks all remain (out of scope).

**Verdict: defect #3's isolated oval pad / hard rim / deep under-shadow is
resolved locally at all four cited views; overall vulva is still NO-GO for
visual acceptance because defects #1/#2 and the anus remain. Gates all green,
anchors unchanged.**
