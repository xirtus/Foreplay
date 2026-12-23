# Vulva neutral aperture — closed slit pass 1

**Mode:** ENGINE R&D. **Branch:** `codex/genny-vulva-neutral-slit` from
`050573d3` (round-12 handoff). Only `pelvic.rs`, two gate files and this
report; no other anatomy.

## What changed

The neutral introitus cut is now the vr14 closed slit: `VULVA_APERTURE_RX_H`
0.00315 h → **0.00044 h** (half-width); `RY_H` stays 0.00037 h. The old wide
0.00315 h ellipse is retained as the **fully open** endpoint:

- `VULVA_APERTURE_OPEN_RX_H = 0.005985` (old 0.00315 × 1.9 state stretch),
- `VULVA_APERTURE_OPEN_RY_H = 0.000703` (old 0.00037 × 1.9),
- `vulva_aperture_state_factor(s) = s²(3−2s)` (eased, `s = max(vestibule_open,
  labial_spread)`) replaces the old linear `1 + 0.9 s`. At s=0→closed slit;
  s=1→ the previous 20 × 2.4 mm open seam. Linear stretch could not be kept:
  shrinking rx and keeping the linear 1.9× gave a 2.9 mm "open" seam.
- `vulva_aperture_radii_h(s)` now feeds both `female()` and
  `aperture_ellipse()` (the dense-bed mask follows the neutral slit / open
  state).
- `vulva_aperture_throat_scale(s) = 0.649 · rx(s)/0.00315`: the deepest
  throat ring follows the live cut radius. At s=1 it is unchanged
  (0.649 × 1.9); at neutral the 42-vertex ring becomes the 10-vertex ring
  of the slit, 1.079× the seam width instead of flaring 7×. `mid_amp` now
  uses the live `ap_rx` too.
- Gate `pending_neutral_aperture_is_a_closed_slit` → **active**
  `neutral_aperture_is_a_closed_slit` (printed 1.48 mm ≤ 1.5 mm).
- `people.rs`: two hard-coded loop-count expectations (602 = 560+42;
  `inner_ring.len() == 42`) were tied to the old wide ellipse. They now
  assert the structural contract (outer rim 560, appended throat ring ≥ 8
  and one vertex per seam vertex) and use the new throat-scale helper;
  neutral boundary 570 (560+10), open 642 (560+82) unchanged at s=1.

## Measured

| state | seam w×h (mesh_measure `rim_seam_vertices`) | seam bbox area ratio | cut loop |
|---|---|---|---|
| neutral | **1.48 × 1.23 mm** | 1× | 10 |
| open (spread=open=1) | **20.20 × 2.41 mm** | **26.3×** (≥2) | 82 |

- Open endpoint and throat ring: bbox 21.48 × 2.52 mm; `ap_tris` 2 both states.
- Neutral seam centre still on the canal introitus; deepest ring centre off
  the canal axis < 0.0002 h; throat width / seam width 1.079 (≤1.15).
- Straight-back ray from seam centre still enters the throat (open behind
  the slit gate passes).
- Midline, depth profile, hood, minora, symmetry, self-intersections,
  winding, area under pose: all still pass.

## Gates run (after code+test edits)

| suite | result |
|---|---|
| vulva_mesh_measure | **18 pass / 0 fail / 4 ignored** (was 17/0/5) |
| vulva_layer_occlusion_gate | 3 pass |
| perineum_anus_gate | 8 pass |
| pelvic_pose_coupling_gate | 2 pass |
| skin_bed_seam_gate | 1 pass |
| crotch_resurface_gate | 2 pass |
| crotch_front_resurface_gate | 2 pass |
| people | 28 pass / 2 expected count failures in the first run; both updated gates re-run individually and pass (30/30 not re-run end-to-end before commit) |

## Probe log (honest)

- baseline 050573d3: neutral 10.42 × 1.27 mm, gate FAIL; 17 pass/5 ignored.
- neutral rx 0.00045 h + eased state: 1.51 mm → **FAIL by 0.01 mm** (the 3 %
  rim scallop makes the box slightly wider than 2·rx); open 20.204 × 2.408 mm,
  ratio 26.32×; mesh_measure 17 pass/5 ignored.
- neutral rx 0.00044 h + eased state: **1.48 mm PASS**; same open endpoint;
  gate un-ignored → mesh_measure 18 pass / 4 ignored.
- An env-parameterised sweep harness (rx 0.00036–0.00052, ry 0.00037–0.00100,
  linear/s²/s³ easing, uniform-shrink) was written and run, but its boundary
  extractor returned `NO SEAM` for every configuration (including the
  unchanged old ellipse), so its rows are **discarded and not evidence**.
  The harness was removed before commit. A working sweep (≥12 configs) is
  still owed; this pass has 3 directly measured configurations.
- Not done: fresh renders, visual review, full `people.rs` end-to-end rerun.

## Residual

- Neutral seam is 1.48 × 1.23 mm — it passes the gate's width rule but is
  still nearly round, not a long vertical slit; a taller vertical seam
  (neutral ry / state endpoint) was not swept with a working harness.
- Visual acceptance not re-checked; no new render set.
