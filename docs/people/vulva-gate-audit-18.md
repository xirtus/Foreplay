# Vulva gate audit 18 — overhang gate definition fix (absolute projected areas)

**Mode:** ENGINE R&D. **Branch:** `codex/genny-gate-audit-5` from the registered
candidate **63937166** (reference preset + dense skin-bed). Only
`crates/foreplay-people/tests/vulva_mesh_measure.rs` + this report; no anatomy.

## Why the old overhang target was wrong

The pending gate required **>= 20 % of the clit-window grid triangles**
back-facing. On the registered candidate the window is **5602 grid tris by
centroid (5748 by bbox overlap; the figure the lead quoted)** instead of
vr14's **1665** — the dense skin-bed + registered PCHIP remap shrank the
triangles. 20 % would need ~1120 back-facing grid triangles; a small hood (a
few-mm shell) could never do that. The criterion was mathematically
unsatisfiable, not a target.

The double-hit area also multiplied a per-cell count by the pre-remap
`dx*dy`; after the PCHIP row remap those cells are not square in world space.

## New definition (vr14-derived, absolute)

- **Sampling:** regular world-space grid at **0.12 mm pitch** (the vr14
  definition), inside the clit window: `|x| <= 0.007 h`,
  `|y - (y_pubis - 0.0007 h)| <= 0.012 h`, grid triangles only (throat/collar
  excluded, as in vr14).
- **Double-hit:** front ray; count sample points whose second surface is
  `< 6 mm` behind the first (separation > 0.05 mm so two triangles sharing an
  edge cannot fake a hit). Area = samples * pitch².
  Target **>= 8 mm²** (vr14 reference: 18.88 mm² Vicky, 18.49 Mandy,
  22.88 Nicole; accepted 8–10 mm² band).
- **Back-facing:** absolute projected XY area of grid triangles with
  `n_z < 0` in the window: sum |n_z|/2. Target **>= 1 mm²** projected
  underside patch. The 20 %-of-triangles rule is retired; the reference
  33.1 % back-facing share is reported for information only (its triangle
  count is a different 1665-tri window).
- **No percentage criterion remains.**

## Measured on 63937166

```
clit window grid tris: 5602 (centroid-in-window; 5748 bbox-overlap)
projected window area: 595.38 mm2
double-hit (0.12 mm pitch): 0.03 mm2 (2 samples)   target >= 8 mm2
projected back-facing: 0.04 mm2 (1 tri; 0.01 % area)  target >= 1 mm2
```

The gate still fails honestly: **there is no real undercut yet** (the shell
attempt was rejected). It now measures success at the right scale instead of
requiring an impossible fraction. `pending_clitoral_hood_has_an_overhang_and_covers_the_glans`
stays `#[ignore]` with the new numbers in its message.

## Tests on this branch

```
cargo test -p foreplay-people --test vulva_mesh_measure
  → 12 passed; 0 failed; 9 ignored
cargo test -p foreplay-people --test vulva_mesh_measure -- --ignored
  → 0 passed; 9 failed (all remaining pending gates, unchanged)
```

All other gate definitions and results from audit-17 (depth 6.65/4.41/1.77/8.28,
midline 0/7, state aperture 3.61x, rim flush restoration...) are unchanged.
