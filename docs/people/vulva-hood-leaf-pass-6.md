# Vulva hood leaf pass 6 — asymmetric fan leaf replaces the rounded cap

**Date:** 2026-12-23. **Mode:** ENGINE R&D.
**Branch:** `codex/genny-vulva-hood-leaf` from `a40063f3` (composed candidate:
round-10 handoff, closed hood shell pass 5, exact boundary occlusion, perineum
seam fix, all active gates green).
**Files:** `crates/foreplay-people/src/pelvic.rs` (hood shell block only;
temporary shape-sweep harness removed), this doc, `docs/people/figures/vulva/hl1-*.png`.

## Verdict

The symmetric rounded-U "bonnet" (pass 5: 10 mm wide pillow, hem a round U) is
now an **asymmetric fan leaf**: a **4.0 mm root** fans to a **10.4 mm lower
edge**, the hem is **slanted** (the +x side hangs to **y = 839.86 mm**, 0.758 mm
below the glans anchor 840.618, while an arch at u = −0.25 lifts the hem to
≈ 841.8 mm there so the upper **glans is uncovered**), and the z field carries
a forward **ridge** on the low side, a **trough** on the raised side and a
**twist** — left/right folds instead of a symmetric bowl. It is still the same
closed genus-0 pillow-shell topology (1628 tris / 816 verts, chi 2, 0 boundary
edges) with a real rolled hem and underside. SI 0.

All active gates green on this commit: `vulva_mesh_measure` **17 passed / 0
failed / 5 ignored** (the 5 pending are unchanged), `vulva_layer_occlusion_gate`
**3**, `perineum_anus_gate` **6**, `people` **30**, `pelvic_pose_coupling_gate`
**2**. No gate or test was relaxed; `vulva_mesh_measure.rs` is untouched vs
a40063f3. Overhang 19.22/19.15, depth 6.67/4.03/1.34/7.93 and minora span are
unchanged (the 121×161 grid is untouched; those gates pass).

## Geometry

Mid surface `mid(u,v)`, u across −1..1, v root (row JROOT=30, y 845.29 mm) to
hem. All constants in metres, pass-6 sweep winner (variant 6):

```
w(v) = 0.0020 + (0.0052 - 0.0020) * v          # narrow root -> fan
x    = u * w(v)
e(u) = 0.30 + 0.70 * sqrt(1 - u^2)
D(u) = 0.00505 * e(u) * (1 + 0.30*u)
       - 0.00505 * 0.22 * exp(-((u + 0.25)/0.30)^2)   # arch raises the hem
y    = y_root - D(u) * v
z    = z_root(x) + 0.05 mm
       + 0.4*e*v + 0.0013*e*sin(pi v) + 0.00065*smoothstep(0, .16, v)
       + 0.0008*u*v                                        # twist
       + 0.0009 * exp(-((u - 0.35)/0.28)^2) * sin(pi v)     # ridge (low side)
       - 0.00035* exp(-((u + 0.45)/0.22)^2) * sin(pi v)     # trough (raised side)
```

* `z_root(x)` is the same local upper envelope (max row-30 sheet z within
  |dx| ≤ 1.6 mm) as pass 5; root row sits 0.05 mm above it.
* Thickness is still vertical (`mid ± 0.5·T`), `T0 = 0.4 mm`,
  `T = T0·cos(pi u/2)^0.7 · smoothstep(0, .18, v)`; root row and the two
  lateral columns have T=0 and share vertices (closed genus-0 shell).
* Bounds: x −5.20..+5.20 mm (**10.4 mm** ≤ 0.007 h = 11.62 mm), y
  839.86..845.29, z 73.51..81.00 mm. Hem is 0.758 mm below the glans anchor.
* Back-facing projected area 37.57 mm² (814 tris), front-facing 37.57 mm²
  (front ≥ back gate passes), nearest sheet vertex 0.092 mm (root seated).
* The arch at u=−0.25 (x = −1.3 mm at the hem) puts the hem at y ≈ 841.83 mm,
  above the glans surface there (glans bump spans y 839.94..842.43) — part of
  the glans is visible instead of being fully covered.

### Two coupled fixes found while validating (both are geometry-preserving)

1. **Anchor columns stay the pass-5 u-uniform columns.** `add_rest_offsets`
   computes the wrapped pubic-landmark shift as the mean offset over the layer's
   anchor list, so a fan-shaped (x-based) anchor distribution moved that mean by
   0.004 mm. In the wrapped test the rebuilt height field then sheared at
   hip_flex45 (stretch max 1.0837 at W_HEM 5.2, 1.1015 at 5.0) vs 1.0022 on the
   pass-5 anchor distribution. `mk` now takes the anchor column from
   `round(60 + u*0.005/0.000596)` (identical to pass 5's columns) while the
   bind column still follows x. `pelvic_pose_coupling_gate` 2 pass.
2. **W_HEM = 5.2 mm, not 5.0.** At 5.0 the people suite's degenerate-triangle
   gate flagged one hood-hem sliver at case 0 (area 7.3e-9 m² < 1e-8); 5.2 is
   clean. HEM 5.0 also made the wrapped shear worse (1.1015). 10.4 mm total
   width is still inside the 0.007 h gate.

## Shape sweep — 17 configs (release, env-parameterised harness, removed)

Sweep ran the hood gate + self-intersection gate per config (0.6 s each). SI
column = non-adjacent pairs (shell×shell / shell×sheet / sheet×sheet). "gate"
= hood gate; "f<b" = only the `front-facing ≥ back-facing` comparison failed
(areas equal to 2 dp; the two projected graph layers are analytically equal, so
this is a floating-point tie). Shared harness base had drop 4.97 mm for rows 0
and 1 (pass-5 original was 4.94) so the control row is not an exact pass-5 copy.

| # | shape | width mm | y_min mm | z mm | back mm² | SI | gate |
|---:|---|---:|---:|---|---:|---:|---|
| 0 | control, 10 mm symmetric rounded U | 10.0 | 840.17 | 73.41..80.30 | 43.05 | 0 | f<b FAIL |
| 1 | fan only (2.0→5.0) | 10.0 | 840.17 | 74.30..80.30 | 38.74 | 1 (ss) | FAIL |
| 2 | fan + slanted hem | 10.4 | 839.82 | 74.30..80.30 | 40.72 | 0 | pass |
| 3 | 2 + arch at u=−0.25 | 10.4 | 839.84 | 74.30..80.30 | 37.56 | 0 | pass |
| 4 | opposite slant | 10.6 | 839.82 | 74.30..80.30 | 41.46 | 0 | pass |
| 5 | deep fan 2.8→10.8 + arch | 10.8 | 839.57 | 74.30..80.30 | 39.03 | 0 | pass |
| **6** | **full leaf: fan + slant + arch + ridge/trough/twist** | **10.4** | **839.86** | **73.51..81.00** | **37.57** | **0** | **pass (chosen)** |
| 7 | full leaf, lower drop + stronger arch | 10.6 | 840.03 | 73.60..81.02 | 36.20 | 0 | f<b FAIL |
| 8 | centre notch (symmetric slit) | 10.6 | 840.23 | 74.30..80.30 | 37.28 | 12 (shell×sheet) | FAIL |
| 9 | central ridge + hem curl | 10.4 | 839.98 | 73.75..81.07 | 37.05 | 0 | f<b FAIL |
| 10 | modest fan (2.8→4.8), stronger slant | 9.6 | 839.73 | 74.23..80.30 | 39.00 | 0 | pass |
| 11 | right-swept fan (opposite side open) | 9.8 | 839.70 | 74.23..80.30 | 35.73 | 0 | pass |
| 12 | fold-heavy leaf | 10.2 | 839.85 | 73.32..81.42 | 37.20 | 1 (ss) | FAIL |
| 13 | deep rounded hem (efloor .18), fan + arch | 10.4 | 839.62 | 74.27..80.30 | 39.52 | 0 | pass |
| 14 | narrow leaf, late fan, width 9.2 | 9.2 | 839.92 | 73.53..81.13 | 31.13 | 0 | f<b FAIL |
| 15 | early fan (w_pow .7), fan + arch + ridge | 10.4 | 839.86 | 73.51..80.89 | 38.40 | 0 | f<b FAIL |
| 16 | full leaf, low drop (centre near anchor) | 10.4 | 840.04 | 73.50..81.09 | 35.62 | 0 | pass |

Rendered shortlist (clit zoom front): 3, 5, 6, 13, 16. 3 and 13 are clean
fan+arch leaves, 5 is a deeper fan, 16 a milder fold; 6 was chosen because it
keeps the fan/slant/arch that reads as a leaf while adding the one-sided
ridge/trough/twist folds the brief asked for, with the best glans reveal/tone
balance. Rejected: V8/V12 (SI), V1 (SI, fan-only silhouette still reads as a
pillow), all f<b rows (gate).

## Visual verdict (honest)

Renders (`vulva_review`, vr14 cameras; `hl1-*.png`):

- [hl1-clit-zoom-front.png](figures/vulva/hl1-clit-zoom-front.png)
- [hl1-clit-zoom-three-quarter.png](figures/vulva/hl1-clit-zoom-three-quarter.png)
- [hl1-clit-zoom-under.png](figures/vulva/hl1-clit-zoom-under.png)
- [hl1-closeup-front.png](figures/vulva/hl1-closeup-front.png)
- [hl1-closeup-three-quarter.png](figures/vulva/hl1-closeup-three-quarter.png)
- [hl1-under.png](figures/vulva/hl1-under.png)
- [hl1-open-front.png](figures/vulva/hl1-open-front.png)

Compared with pass 5 (`hs1-vr14-clit-zoom-front.png`, the symmetric rounded
cap): the front zoom is no longer a rounded U bowl. It reads as a thin leaf
whose narrow root opens into a wider fan; the hem sweeps down on the +x
(right) side to a tip below the anchor while an arched, higher hem on the left
shows the glans beneath; the front lit side has a ridge fold, the raised side a
trough and the whole leaf is slightly twisted (three-quarter view shows the
fold). The underside view still shows a real closed underside/rolled hem, no
holes, no cat ears. Closeup front: the cap is gone; the leaf is visibly
asymmetric. Open state still passes the mesh gates.

Caveats (not final acceptance): the raised/arched side shows some wrinkled
shading (smooth normals across the fan/arch); the leaf is still small relative
to the sheet; the glans reveal is partial, not a deep retracted prepuce; the
rest of the rounds's open items (lumpy plates, lower skirt) are untouched.
This is a shape-only pass at the same topology/size (10.4 mm wide vs pass-5
10.0).

## Tests run (release, CARGO_TARGET_DIR = sibling hood-shell target)

```
cargo test --release -p foreplay-people --test vulva_mesh_measure      # 17 pass / 0 fail / 5 ignored
cargo test --release -p foreplay-people --test vulva_layer_occlusion_gate  # 3 pass
cargo test --release -p foreplay-people --test perineum_anus_gate      # 6 pass
cargo test --release -p foreplay-people --test people                 # 30 pass
cargo test --release -p foreplay-people --test pelvic_pose_coupling_gate   # 2 pass
```

Hood gate print:
`hood shell: 1628 tris, bbox x -5.20..5.20 y 839.86..845.29 z 73.51..81.00 mm
(glans anchor y 840.618 mm); back-facing 37.57 mm2 (814 tris), front-facing
37.57 mm2; nearest sheet vertex 0.092 mm`.

Self-intersection gate: 0 pairs (shell×shell 0, shell×sheet 0, sheet×sheet 0).
Topology gate: 2 components (annulus + closed genus-0 shell), loops [560, 42],
chi 2, 0 boundary edges, nonmanifold 0, winding 0.

## Next

- If desired: damp the arch a touch to smooth the wrinkled lighting; try a
  centre/offset slit variant that passed mesh gates (none did at SI 0 in this
  sweep); glans reveal is already partial.
- Leave topology gate and all active gates as-is; do not revisit the wrapped
  anchor-column coupling change without checking pose 2.
