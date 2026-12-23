# Vulva outer-rim taper pass 1 — the rectangle is the majora/row-shift support, not the grid rim

**Mode:** ENGINE R&D. **Branch:** `codex/genny-vulva-rim-taper` @ parent `050573d3`.
Worktree `.../.worktrees/genny-vulva-rim-taper`. No push.

## Verdict

The outer grid rim itself is already flush: the 560-vertex rim sits median
**0.200 mm** / max **0.256 mm** above the dense bed (unchanged gate result), so
the "rectangular apron" was **not** the height field ending at the boundary —
the `w` smoothstep at the rim already has zero value and zero slope there.

Two other support windows were drawing the rectangle:

1. **`vulva_z_shift` lateral feather.** The row-only registration shift was
   applied at full strength across ±24 mm (its `shift_w` was a 20-column end
   feather of the 71 mm sheet). Its ±5 mm anchor ramps therefore drew two
   straight horizontal ledges across almost the whole width, ending in straight
   vertical steps at ±24 mm — the "rectangular slab".
2. **Labia majora envelope.** `env = (1 − tv²)^0.80` and
   `latp = (1 − lv²)^1.15` are a Cartesian product support (a literal rectangle
   in t × |x|) and the 0.80 power has **infinite slope** at |tv| = 1, so the
   slab's top edge was a hard luminance step (top edge y≈640: before 84.4→92.4
   = +8.0, after 84.4→82.8 = −1.6).

### Kept change (crates/foreplay-people/src/pelvic.rs only)

```
- let env  = (1.0 - tv*tv).powf(0.80)
+ let env  = (1.0 - tv*tv).powf(0.80) * (1.0 - smoothstep(0.75, 1.0, tv.abs()))
- let latp = (1.0 - lv*lv).powf(1.15)
+ let latp = (1.0 - lv*lv).powf(1.15) * (1.0 - smoothstep(0.75, 1.0, lv.abs()))
...
- let shift_w = smoothstep(0.0, 4.0, j) * smoothstep(0.0, 20.0, i.min(NX-1-i))
+ let shift_w = smoothstep(0.0, 4.0, j) * (1.0 - smoothstep(0.0025, 0.008, ax))
```

The lateral shift window is flat (1) for |x| < 0.0025 h (4.16 mm), zero from
0.008 h (13.3 mm): the midline anchors (column 60) keep their exact calibrated
z (max anchor dz **0.17 mm**, same as base), the depth profile (±2.4 mm) and
minora crests (±4 mm) stay inside the flat part, and the wings return to the
bed. No grid/topology change: boundary loops stay **[560, 42]**, V used 20439
unused 26, E 60709, F 40272, boundary edges 602, components 2, chi 2.

## 20 probes (seed-12, `vr14-closeup-front`, same camera/pose)

Rim-flush geometry never moves (median 0.200 / max 0.256 mm all variants);
`bot_sku`/`side_sku`/`absmax` are from the grid-lift probe (mm), `anchor` is
the worst |dz| at glans/introitus/fourchette (landmark gate tolerance 0.60).

| # | probe | anchor dz | rim / bot_sku / side_sku | verdict |
|---|---|---:|---|---|
| 0 | baseline `050573d3` | 0.17 | 0.256 / 2.884 / 0.523 | block + full-width bands |
| 1 | taper w v0=.16 v1=.12 u=.16 | **1.92** | 0.256 / 3.077 / 0.449 | glans anchor broken (rejected) |
| 2 | taper .20/.14/.20 | **3.38** | 0.256 / 3.168 / 0.418 | rejected |
| 3 | taper .24/.16/.24 | **4.40** | 0.256 / 3.139 / 0.418 | rejected |
| 4 | taper .16/.12/.16 cosine | **1.85** | 0.256 / 3.060 / 0.450 | rejected |
| 5 | taper .16/.12/.16 linear | **2.48** | 0.256 / 3.179 / 0.433 | rejected |
| 6 | taper v0=.12 u=.20 | 0.21 | 0.256 / 2.884 / 0.461 | only 14k px changed, no visual gain |
| 7 | taper u=.28 | 0.21 | same | no effect (field already 0 in wings) |
| 8 | shift window flat .004 full .010 | 0.17 | same | band ends at ±16.6 mm; >15-count 807→353 |
| 9 | shift window .004/.016 | 0.17 | same | band wider than #10 |
| 10 | shift window .006/.018 | 0.17 | same | band wide |
| 11 | shift window .003/.010 cosine | 0.19 | same | band narrower |
| 12 | shift gaussian sigma .006 | 0.17 | same | no hard zero, retained tail |
| 13 | shift gaussian sigma .010 | 0.17 | same | wider than cosine |
| 14 | shift .004/.014 linear | **0.75** | fails landmark | rejected |
| 15 | shift flat .0025 full .007 | 0.17 | same | band ±11.6 mm, clean |
| 16 | shift .0025/.008 (kept) | 0.17 | same | band ±13.3 mm, gates green |
| 17 | shift .003/.008 | 0.17 | same | equivalent |
| 18 | shift .002/.006 | 0.17 | same | narrowest; band ±10 mm |
| 19 | majora pow 1.6 (only) | 0.17 | same | top edge gone, side box remains |
| 20 | majora window .25 (kept) | 0.17 | same | top edge step +8.0→−1.6, wings rounded |
| 21 | majora win .35 | 0.17 | same | softer, less wing volume |
| 22 | **kept combo (#16 + #20)** | **0.17** | **0.256 / 2.884 / 0.478** | all gates green |

Conclusion on the field-taper approach: **widening `w` is blocked by the
registered anchor gates** — any wider v-taper lowers the glans row by 1.85–4.4 mm
because the glans sits only 17 rows above the bottom rim. That is why the
taper fix is the two support windows above, not a wider boundary feather.
The rim already satisfies the "zero/flush at boundary" requirement (0.200 /
0.256 mm) and the hole-free/topology gates stay unchanged.

## Metrics (kept combo vs baseline, 1400² closeup front)

| metric | before | after |
|---|---:|---:|
| luminance step at majora top edge (y 620→650) | +8.0 | **−1.6** |
| pixels with row |dL/dy| > 15 (max over rows) | 807 | **243** |
| pixels with row |dL/dy| > 5 (max over rows) | 908 | **636** |
| lower-band max |dL/dy| (peak) | 93.09 | 93.38 (unchanged: centre anchor ramp) |
| lower-band p99 |dL/dy| | 27.04 | **14.10** |
| global p99 |dL/dy| | 7.37 | **3.70** |
| changed pixels (>2/255) | — | 155,650 / 1.96 M (mean 1.82) |
| rim flush (median / max) | 0.200 / 0.256 mm | 0.200 / 0.256 mm (unchanged) |
| boundary loops | [560, 42] | [560, 42] |
| minora ridge | span 9.2‰, FWHM 1.4‰, prom 2.6‰ | 9.2‰, 1.4‰, 2.6‰ (gate ok) |
| depth profile / midline window | 0/7 fail, worst 5.498 mm | 0/7 fail, worst 5.498 mm |

## Gates (after baking the two changes, no env switches)

```
vulva_mesh_measure      17 passed, 5 ignored
vulva_layer_occlusion    3 passed
perineum_anus_gate       8 passed
people                  30 passed
pelvic_pose_coupling     2 passed
skin_bed_seam_gate       1 passed
crotch_front_resurface   2 passed
crotch_resurface_gate    2 passed
```

(Topology: loops [560, 42], nonmanifold 0, inconsistent-winding 0; hood shell
1628 tris/816 verts unchanged; open boundary loops [560, 82] still gate-pass;
rim flush test passed.)

## Renders (`docs/people/figures/vulva/rim1/`)

* `before-closeup-front.png` — baseline `050573d3` (same file as compose4).
* `vr14-closeup-front.png` — kept: no box top edge, rounded wings, band
  confined to the central ±13.3 mm; still a **central** anchor cliff.
* `vr14-closeup-three-quarter.png`, `vr14-open-front.png` and the rest of the
  21-shot review set (natural/under/low-front/clit-zoom/open/perineum/pb1).

## What is still wrong / honest limits

* The centre of the bands still has a 93/255 luminance step at y=927, x=651:
  that is the registered glans/introitus/fourchette anchor ramp (−5.52/+3.76/
  −1.75 mm over ~1 mm of y). Keeping the anchor gates keeps that cliff; it is
  now confined to the central strip.
* The three-quarter view still shows the layer's rectangular **outline** (the
  perimeter seam line where the layer normal meets the clipped bed). Its
  positions are flush (0.200/0.256 mm) and the boundary is welded; the faint
  outline is a normal/shading seam, not a geometric crack.
* The wavy edge below the layer is the dense-bed → coarse-host boundary
  (t≈−0.0147), not the vulva layer; unchanged here.
* No visual acceptance claimed — this is a partial (rectangle/ledge) fix.
