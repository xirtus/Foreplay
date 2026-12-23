# Vulva topology pass 2 — seam-tip self-intersections: 18 → 0

**Mode:** ENGINE R&D. **Branch:** `codex/genny-vulva-topology-2` from
`0808c73c` (spike-free seam-following collar; 13 active mesh gates).
Only `crates/foreplay-people/src/pelvic.rs` and
`crates/foreplay-people/tests/vulva_mesh_measure.rs` changed (plus this note).

## The defect

After the spike-free collar (`542a0584`) the layer had 18 non-adjacent
self-intersecting triangle pairs, all detail×detail, in two clusters at the
two sharp seam tips: 9 `q→ring0 × ring0→mid`-adjacent and 9
`ring0→mid × ring0→mid` per pair of tips. They involve the ring-0 skirt
vertices `ids0` and the planar mid ring.

## Root cause (measured, not guessed)

The seam oval is **tilted**: its snapped z is a linear height fit
`z = mz + slope·(y − my)` (slope ≈ −0.39 on woman 12). `ids0` was the seam
oval pushed straight back, so it kept that tilt. The mid ring is a planar
x–z ellipse at constant y, `z = z0 + mid_amp·sinθ`, with **no** such tilt.
The `ids0 → mid` band was therefore the surface that rules one boundary with
z-amplitude `slope·ry` (both signs, proportional to `sinθ`) against a
boundary with `mid_amp·sinθ`. Its two rims twist with different amplitudes,
so the band folds over itself across the tips. A synthetic check of the same
rings with the tilt removed (`a = slope·ry = 0`) is self-intersection-free
for the same diagonal; re-adding only the tilt produces the crossings.
The 3% alternating seam scallop was tested and is not the cause.

## Fix (two local, index-free changes)

1. **Flatten the ring-0 skirt ring** in `pelvic.rs`: `ids0` z is now
   `c0[2] − skirt` (the mean seam depth minus the skirt) instead of
   `sp[2] − skirt`. The rim strip (seam → skirt) absorbs the ≤0.24 mm tilt;
   the skirt → mid band now runs from a flat x–y oval to the x–z ellipse and
   is twist-free. This alone: **18 → 2** (both residual pairs at the +x tip).
2. **Split the `ids0 → mid` twist quad along its shorter diagonal**
   (squared-distance test per quad, `d1 < d0` flips). This removes the last
   two chordal crosses on the high-curvature tip without touching the
   topology, radius, seam oval, thresholds or vertex count (no new verts).
   It is not a magic index: it is the locally Delaunay diagonal of each
   non-planar quad. This alone over the flattened band: **2 → 0**.

The seam oval, `mid_amp`, `mid_y`, `skirt`, station-1 alignment, seam vertex
count (42), aperture widths and all bind/anchor data are unchanged. The
26 unreferenced grid vertices (cut-away aperture interior) were not touched:
compaction is still pending (it needs an exported grid-index map because 15
measurements slice `layer_pos[..NX*NY]`).

## Before → after (woman 12, 1.66 m, 60 kg, rest)

| metric | `0808c73c` | this commit |
|---|---|---|
| non-adjacent self-intersecting pairs | **18** | **0** |
| — detail×detail | 18 | **0** |
| — grid×detail | 0 | 0 |
| unreferenced vertices | 26 / 19649 | 26 / 19649 |
| collar/throat back-facing detail tris | 165 / 336 | 165 / 336 |
| global row max off-axis | 3/7 | 3/7 |
| neutral aperture seam | 10.42 × 1.27 mm | 10.42 × 1.27 mm |
| detail triangles | 336 | 336 |
| layer vertices | 19649 | 19649 |

Thresholds were not relaxed.

## Gate

- `pending_built_layer_has_no_self_intersections` → **re-enabled** as
  `built_layer_has_no_self_intersections` (the `#[ignore]` is gone).
- `cargo test -p foreplay-people --test vulva_mesh_measure`:
  **14 passed, 0 failed, 7 ignored** (13 old active + the new one).
- The other 7 pending gates still fail with the same numbers (26
  unreferenced, 165 backfaces, 3/7 off-axis rows, 10.42 mm seam, minora
  ridge, no overhang, no anus) — no stale ignore reason was edited.
- `people`: **29 passed**; `pelvic_pose_coupling_gate`: 2 passed;
  `skin_bed_seam_gate`: 1 passed.

## Probes (all measured by the same 18-pair counter)

1. Mid ring x unscalloped (`ap_cx + ap_rx·cosθ`): 18 → 18 (not the cause).
2. 84-vertex mid ring, every seam edge split at the angular midpoint with
   matched 42→84→42 strips: 18 → 28 (more chordal quads, still twisted).
3. Insert exact tip samples (θ = 0, π) into the mid ring when the equal-arc
   seam sampling straddles them (3-triangle fans): 18 → 20.
4. Flatten ring-0 skirt z to mean seam depth − skirt: 18 → **2**.
5. Flatten + flip diagonal of the +x tip quad (index 18): 2 → 0.
6. Flatten + per-quad shorter-diagonal rule: 2 → **0** (kept; index-free).
7. Topology/contract checks after each: boundary loops [560, 42], 0
   inconsistent winding, 0 non-manifold edges, 42 seam verts.
8. Python re-implementation of the strip: ideal rings 0 hits; tilt only 12;
   actual 9 (one tip), matching the Rust counter.

## Reproduce

```
cargo test -p foreplay-people --test vulva_mesh_measure
cargo test -p foreplay-people --test vulva_mesh_measure -- --ignored --nocapture
```
