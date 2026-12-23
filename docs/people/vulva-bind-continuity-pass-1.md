# Vulva bind-frame continuity — pass 1 (negative result + measurements)

**Mode:** ENGINE R&D. **Branch:** `codex/genny-vulva-bind-continuity` @ `625e2c7c`
(worktree `.../fp-engine/.worktrees/genny-vulva-bind-continuity`). **No
pelvic geometry change kept** — the bind-frame hypothesis was probed and did
not survive measurement; every experimental source edit was reverted and the
baseline gates are green again. Adds: this doc, the `bind_continuity_probe`
example, two diagnostic env switches in `vulva_review`, and the `bc1-*`
renders.

## Verdict in one paragraph

The 121×161 layer has **49 host triangles / 26 colour anchors**, and `place(rest_skin)`
reconstructs `rest_positions` to **1.075e-6 m**. The dihedral angle across
grid edges that cross a host-triangle / anchor boundary is **the same as**
across non-boundary edges, both at rest and in a hip-flex+45° pose. The 49
host-bind triangles are exactly rigid in that pose (**all edge length ratios
= 1.000** — the host pelvis region is 100 % sacrum-weighted, as the pose gate
already asserts), so a smooth blended frame is a common-rotation no-op there.
A true layer-only render (`VR_LAYER_ONLY`, which also removes the coarse base
body; the audit's `VR_NO_BED`/`VR_NO_PBED` did **not**) shows **no sharp
luminance edge at the four audit columns** (20/44/76/101 at row 80). The
audit's "bind-frame tangent jump" is therefore not supported by the geometry
it was inferred from. Its own section-4 census (44 % of layer-won pixels have
another surface within 1 mm, 252,573 px at 0.1–0.3 mm) remains the concrete
explanation for the composite blotches; that is the visibility agent's scope.

## Measured facts (baseline, no source change)

Probe: `cargo run --release -p foreplay-people --example bind_continuity_probe`
(`PersonRecipe::woman(12, 1.66, 60.0)`: h 1.6634 m, layer 19,649 verts = 19,481
grid + 168 extra).

| quantity | value |
|---|---|
| distinct host triangles / `anchor_vertex` groups | 49 / 26 |
| `place(rest_skin)` vs `rest_positions`, max | 1.075e-6 m |
| `Motion::Idle, t=0` vs rest | uniform 4.000 mm root translation only |
| host-bind triangles, hip_flex45 edge length ratio | min 1.000, max abs dev 0.000 |
| `>10°` grid-edge dihedral at boundary vs non-boundary (rest, vertical) | 300 of 3450 vs 1327 of 15590 |
| same, horizontal | 255 of 2018 vs 1519 of 17062 |

Dihedral (deg) across grid edges, boundary = edge whose endpoints change
`host_bind().0` or `anchor_vertex`; value = angle between the area-averaged
normals of the two adjacent grid cells.

| surface | edges | p50 | p95 | p99 |
|---|---|---|---|---|
| rest, vertical boundary | 3450 | 0.95 | 20.69 | 77.53 |
| rest, vertical non-boundary | 15590 | 0.83 | 17.77 | 80.87 |
| rest, horizontal boundary | 2018 | 0.82 | 20.54 | 117.74 |
| rest, horizontal non-boundary | 17062 | 0.70 | 22.08 | 112.78 |
| hip_flex45, vertical boundary | 3450 | 0.95 | 20.67 | 77.53 |
| hip_flex45, vertical non-boundary | 15590 | 0.84 | 17.77 | 80.87 |
| hip_flex45, horizontal boundary | 2018 | 0.82 | 20.48 | 117.76 |
| hip_flex45, horizontal non-boundary | 17062 | 0.70 | 22.04 | 112.78 |

The p95/p99 are both dominated by the designed folds at columns 49–71 and
rows 2–23 / 62 (same numbers before and after the hip flex). There is no
excess at the ~3,450 vertical + ~2,018 horizontal bind-boundary edges.

### Rendered block-edge check (luminance)

Baseline close-up `vr14-closeup-front.png` (1400², span 0.06 h, az 0° elev 2°).
Mean |Δ luminance| per column over rows 300–850 (0–255 scale):

| column (px) | 330 | 364 | 400 | 550 | 567 | 590 | 800 | 833 | 860 | 1020 | 1040 | 1060 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| composed (base+bed+pbed+layer) | 0.16 | 0.12 | 0.15 | 0.14 | 0.09 | 0.17 | 0.51 | 0.31 | 0.10 | 0.11 | 0.12 | 0.14 |
| true layer-only (mono colour) | 0.15 | 0.15 | 0.18 | 0.16 | 0.10 | 0.22 | 0.59 | 0.36 | 0.12 | 0.13 | 0.17 | 0.17 |

Columns 364 / 567 / 833 / 1040 are the audit's four block-edge columns
(crop x 114 / 317 / 583 / 790). Neither render has a luminance step there;
the only strong column belongs to the designed hood/minora fold (≈800–833).
The whole-body **base** column boundary at 198 / 1202 does show a real edge
(22 / 19 per column) in layer-only. So the audit's "blocks" are not a sharp
C1 edge of the layer at those columns.

`VR_LAYER_ONLY` (added this pass) filters the scene to layer triangles only;
`VR_MONO_COLOR` sets every layer vertex colour to one value (proves the
pattern is shading, not the 26 `anchor_vertex` skin colours). Renders:
`bc1-composite-closeup-front.png`, `bc1-layeronly-closeup-front.png`,
`bc1-layeronly-mono-closeup-front.png`, and 900×700 audit crops
`bc1-audit-crop-*.png`.

## Experiments tried (all reverted, no code kept)

| # | change | result | kept |
|---|---|---|---|
| 1 | C1 bicubic (Catmull-Rom) `VulvaPreset::sample` + smooth border window (replace bilinear lattice creases) | dihedral top columns unchanged; row-100 slope jump at col 24/96 still 6.8°; no render change | no |
| 2 | wide soft floor (`softmax` k=0.3‰ h) replacing `(f*w).max(0.00004)` | row-100 6.8°→2.0°, row-140 8.6°→2.7° (mons tail fillet), **but** rim gate failed (rim median 0.405 mm > 0.35) and crotch_front fourchette −0.75 mm > 0.6 | no |
| 3 | blended per-vertex host frames (bary-weighted vertex normals + tangent) | rest exact (1.08e-6 m), pose gate failed: stretch p95 1.095 / max 1.88, area 0.43–1.97, rim p95 1.31 mm | no |
| 4 | twist-propagated vertex tangent field (per-triangle rest→posed polar rotation of the rest tangent) | same pose-gate failure (stretch p95 1.095, area 0.405–1.986, rim p95 1.31 mm) | no |

Why the frame swap cannot be dropped in: the host **triangle** is rigid, but
the per-vertex normal field is averaged over all incident `Basis::triangles`
(some of whose other vertices are not sacrum-weighted); under a pose that
field is not the rigid rotation of its rest value, so blending vertex frames
no longer reproduces the old per-triangle frame's stretch calibration. The
compensating pose gate (stretch p95 < 1.02, area 0.96–1.04, rim p95 < 0.6 mm)
fails. Since the per-triangle frame shows no boundary excess anyway, this
re-derivation is not justified by the measurements.

## What would actually be measured next (visibility agent)

The block metric that the audit's census supports is the competing-surface
one (`Person::mesh` hides only aperture triangles and bed-replaced coarse
tris; anterior bed + coarse base under the 121×161 layer remain). In the
composed close-up, layer-won pixels with another surface within 1 mm: 329,917
(44 %), 252,573 px at 0.1–0.3 mm. Hiding those triangles (the `vulva-visibility`
worktree) is the remaining change; the layer-only render is available here for
before/after comparison.

## Files

* `crates/foreplay-people/examples/bind_continuity_probe.rs` — the dihedral /
  rest-exactness / rigidity probe used for every number above.
* `crates/foreplay-people/examples/vulva_review.rs` — `VR_LAYER_ONLY` and
  `VR_MONO_COLOR` diagnostic switches.
* `docs/people/figures/vulva/bc1-*.png` — before/after-style renders and the
  matched 900×700 crops.

## Remaining / limits

* Probe uses the recipe body only (not the Vicky/Mandy presets); the pose gate
  covers both presets and stays green on the reverted tree.
* No claim about the *source* of the broad tonal plates left in the
  layer-only render; what is excluded is the bind-boundary tangent jump.
* `place(rest)` has the pre-existing 1.075e-6 m floating error (same before
  and after every experiment), far inside 1e-4.

## Gates on the committed (reverted) tree

`cargo test --release -p foreplay-people`:

* lib 27 passed / 2 ignored; `people` 30; `vulva_mesh_measure` 16 passed /
  5 ignored (same pending set); `perineum_anus_gate` 5;
  `pelvic_pose_coupling_gate` 2; `skin_bed_seam_gate` 1;
  `crotch_front_resurface_gate` 2; `crotch_resurface_gate` 2;
  `body_layers` 9; `body_shape` 1; `face_measure` 3; `inner_body` 5;
  `jiggle` 8; `living` 5; `grip` 1; `face_fit_presets` 2.
* Two pre-existing failures reproduce on the clean checkout and are unrelated
  to this pass (no library source changed): `likeness::a_whole_person_is_read_off_a_model`
  (serialised preset has a duplicate `face =` field) and
  `muscles::heavy_man / woman / slim_man` (panics at `muscles.rs:93`).
  Both failed identically with the tracked diff stashed.
