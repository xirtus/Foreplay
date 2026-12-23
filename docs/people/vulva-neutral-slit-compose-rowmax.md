# Compose row-max regression — cause is the rim-taper z-shift window, not the slit

**Mode:** ENGINE R&D. Branch `codex/genny-vulva-neutral-slit`, rebased onto
compose **756dcfc8** (contains rim taper 1dc220c5 + slit 895b39f6 + gate
changes). One-line anatomy fix + this report.

## Failure

`built_mesh_clit_window_row_max_is_the_midline` on compose: **6/7 rows fail
(5 off-axis)**, after 756 activated the |x| <= 0.007 h row-max window.

| row j | t (h) | zmm | imax x | maxz | ±7mm shoulder | gap | central |
|---|---|---|---|---|---|---|---|
| 16 | -0.00090 | -1.37 | 11.325 mm | 0.0731 | 0.0738 | -0.7 mm | no |
| 17 | -0.00068 |  0.07 | 11.325 mm | 0.0733 | 0.0739 | -0.7 mm | no |
| 18 | -0.00047 |  0.89 | 11.325 mm | 0.0735 | 0.0742 | -0.7 mm | no |
| 19 | -0.00025 |  1.68 | 11.325 mm | 0.0738 | 0.0744 | -0.6 mm | no |
| 20 | -0.00004 |  2.46 | 11.325 mm | 0.0742 | 0.0747 | -0.5 mm | no |
| 21 |  0.00018 |  3.22 | 0.000 mm | 0.0753 | 0.0749 | +0.3 mm | yes |
| 22 |  0.00039 |  3.96 | 0.000 mm | 0.0767 | 0.0752 | +1.5 mm | yes |

## Bisect probes (same gate, same instrumented helper)

| pelvis.rs | result |
|---|---|
| compose 756 (rim taper + slit) | **6/7 fail (5 off-axis)** |
| slit reverted (`git diff 1dc220c5 895b39f6 -- pelvic.rs` reversed, rim taper kept) | **identical 6/7 fail** — slit is NOT the cause |
| 050573d3 pelvic.rs (no rim taper, no slit) | **0/7 fail**, all 7 max at x=0, +1.6..+2.3 mm over ±7 shoulder |

The culprit is rim-taper commit 1dc220c5's lateral z-shift window:

```
shift_w = smoothstep(0, 4, j) * (1 - smoothstep(0.0025, 0.008, ax))
```

The row-only registration shift `vulva_z_shift(t_row)` is -5.52 mm at the
glans knot; the rim taper only applied it inside |x| < 0.0025..0.008 h. In
the clitoral window this leaves the ±7 mm shoulder and the ±11.3 mm majora
rising ~0.5–0.7 mm above the (still calibrated) midline. Shrinking the seam
from 42 to 10 vertices does not touch these rows: the aperture's neutral
ry is unchanged and its rows (j ~9–13) are below this window (j 16–22).

## Fix (kept)

Widen the lateral flat core so the whole audit clitoral window keeps the
registration shift:

```
shift_w = smoothstep(0, 4, j) * (1 - smoothstep(0.007, 0.012, ax))
```

(was flat to 0.0025 h, zero at 0.008 h). The majora-envelope window from
rim taper is unchanged. Row-max gate returns to the exact 050 values:
**0/7 fail**, all 7 rows max at x=0, +1.6..+2.3 mm over ±7 shoulder.
Trade-off: the z-shift feather now starts at the audit window edge (11.6 mm)
instead of 4.2 mm; the rim-taper wing lift is reduced there and the full
"rectangular band" benefit at the wings is only partly retained (not
re-rendered in this short pass).

## Verification (after fix, branch @ 756dcfc8 + this commit)

- `vulva_mesh_measure`: **21 pass / 0 fail / 1 ignored** (was 20/0/2 on 756)
- `people`: **30 pass / 0 fail / 0 ignored**
- `vulva_layer_occlusion_gate` 3, `perineum_anus_gate` 8,
  `pelvic_pose_coupling_gate` 2, `skin_bed_seam_gate` 1,
  `crotch_resurface_gate` 2, `crotch_front_resurface_gate` 2 — all pass.

**Verdict: KEEP the neutral slit.** It is orthogonal to this regression;
reverting it does not fix the gate, and the slit is still worth its 1.48 mm
closed-seam / 20.2 x 2.4 mm open-state pass. The compose gate failure came
from the rim-taper shift window and is fixed by widening it.
