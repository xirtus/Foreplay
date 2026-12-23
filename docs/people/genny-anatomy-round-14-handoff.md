# Genny anatomy — round 14 handoff (2026-12-23)

## Current candidate

- **`origin/codex/genny-anatomy-registered-wip`** -> this doc's commit
  (parent **3b5f2a3b**): 22/22 vulva mesh gates, global affine rest-space bind,
  depth-composition gate, 0 competing pixels, continuous C1 structural lane.
- Safe integration baseline: `origin/codex/genny-anatomy-integrated` @ 90b8ae50.
- Candidate kept OFF master and OFF default foreplay-people per Gemini direction.

## Structural results this round

### Global affine rest-space bind (`0bd454bd`, merged as 3b5f2a3b)
- `PelvicAnatomy` stores `host_refs` (unique host vertices + rest positions).
- `place()` fits **one global affine map** x' = M(x−c)+t (f64 least squares)
  to the posed host skin and maps every layer vertex through it. No per-vertex
  host triangle frames / barycentric anchors / anchor columns for female.
- Old per-triangle path stays only as non-affine fallback (male/arbitrary skin).
- Measurements Vicky/Mandy, 21 poses: host affine residual 5.96e-8 / 0 m;
  new place(rest) err 0; new vs legacy worst pose ~1e-5 m. The old 61-vertex
  sacrum island was already rigid, so the geometric change is the removal of
  rounding error, NOT a visual change. All gates green.
- **Visual verdict unchanged (NO-GO)**: fresh render vs compose5 PSNR 70.98 /
  73.97 / 87.23 dB — visually identical. The stacked tile blocks at rest are
  NOT a bind-frame effect. The only truly non-rigid host bind left is the
  dense anterior skin bed (Vicky 80 host verts: 52 sacrum-pure, 28 non-sacrum).
- Docs: vulva-continuous-bind-pass-1.md, cb1-* renders.

### Depth-composition gate (`64359942`, merged as bcb42081)
- New `tests/vulva_depth_composition_gate.rs` (3 pass): rasterises actual
  composed Person::mesh at the vulva_review front camera (400², rest pose,
  seed 12) with separate layer/lower z-buffers.
- Clit-zoom window: pre-occlusion competing base-skin 5,388 px (11.92%);
  after visibility clips **0 (0.0000%)**, no within-1mm, no z-fight,
  layer-won = layer-any = 45,200 = 100% footprint, covered 160,000/160,000.
- Closeup window: old 44–46% number re-measured: pre-occlusion 46.10%,
  after boundary clips **0.00%**. The final review's 44% quote was stale.
- Assertions: competing_any == 0 plus explicit <1% budget; non-vacuity.
- Fixed pre-existing flaky/incorrect test code:
  (1) hood-seat scan used HashSet iteration order step_by(7) -> nondeterministic
      0.074/0.397/0.739 mm; now scans whole grid set -> 0.074 determined.
  (2) lib rim test used raw pre-compaction indices; now grid_map.
- Docs: vulva-depth-composition-gate.md + dc1 class maps.

### Unreferenced vertices cleared (`858cb7c6`, merged as 5c21c9ce)
- Count was stale: at 21af only **2** orphans (centre column, closed-slit cut),
  not 26. Compacted 20337→20335 with exported `grid_map`
  (121×161 slot → compacted index; PELVIC_GRID_NO_VERTEX=u32::MAX).
- All dense-index consumers use grid_map; missing centre slot interpolated
  from neighbours (introitus row 11 z 68.99mm vs anchor 68.89; tol .6mm).
- **vulva_mesh_measure: 22 passed / 0 ignored** (built_layer_has_no_unreferenced_vertices
  now active). people 30; pose 2; occlusion 3; depth 3; perineum 8 etc.
- Docs: vulva-gate-audit-20.md.

## Verification at composed tip (3b5f2a3b)
- debug test run: lib 27 pass / 2 ignored; people 30; pose 2;
  depth-composition 3; vulva_mesh_measure 22 pass / 0 ignored. EXIT 0.
- prior green suites: occlusion 3, perineum 8, skin_bed_seam 1, crotch 4.

## Visual acceptance — still NO-GO
Independent review (docs/people/vulva-final-visual-review.md): still rectangular
stamped plate / stacked tile column, porthole introitus, faceted shield hood,
bright pink anus cap. Structural bind/depth fixes do not change rest render.
Next real visual work requires replacing the rest-space height field /
reference preset with continuous folded geometry (hood blend to anterior
commissure, natural slit closure, recessed anus shading).
- Residual from structural lane: dense skin-bed per-triangle host frames
  across sacrum/femur weight boundary (28/80 non-sacrum Vicky) -> posed seam.
- Depth-composition gate is rest-pose, seed-12 only.

## Queued direction
- Gemini taking more lane-3 work; candidate stays quarantined until visual GO.
- xirtus/genny issue #6: only after GO migrate fixed pelvic geometry into
  crates/genny-pelvis (GPL-3.0-only), anchored to pelvic landmarks and driven
  by PelvicTissueDrive; no more pelvic.rs shipping extension.
