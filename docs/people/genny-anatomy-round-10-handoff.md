# Genny anatomy — round 10 handoff (2026-12-23)

## Current candidate

- **`origin/codex/genny-anatomy-registered-wip`** -> this doc's commit
  (parent **3127c603**): composed candidate + closed hood shell + exact
  boundary-band occlusion + perineum rest-seam fix.
- Safe branch: `origin/codex/genny-anatomy-integrated` @ 90b8ae50.
- Active gates on 3127c603: lib 27 pass/2 ignored, people 30,
  vulva_mesh_measure **17 pass / 5 pending**, vulva_layer_occlusion **3**,
  perineum_anus **6**, pose 2, skin_bed_seam 1, crotch 4.

## New this round

### Boundary-band occlusion — exact clipping (`3fdb5d79`)
- New `PelvicAnatomy::occlusion_mask` returns hidden whole triangles + clips.
  Footprint-straddling lower triangles are split exactly at the sheet boundary
  by subdividing to 2.5 mm leaves and subtracting overlapping sheet triangle
  coverage (f64 convex polygon difference). `Person::mesh` drops clipped
  originals and emits render-only barycentric vertices (position/normal/UV/
  colour interpolated) in a new clip block before the layer. No change to
  skin/bones/weights/layer data.
- Measured (seed-12): boundary-band duplicate rays 19,758/90,118 (21.9%) -> **0**;
  core stays 0; holes 0. New 3rd occlusion gate `boundary_band_has_no_duplicate_coverage`.
- Renders docs/people/figures/vulva/vis2/ (21), before/after vis2-...png.
- Residual: clipped vertex normals interpolated (not recomputed); layer plates
  remain.

### Closed hood shell (`0b6f6807`, pass 5)
- Small separate closed hood shell (thin closed pillow leaf: top+bottom+rolled
  hem) in pelvic.rs. 10.0mm wide, root row 30 on mound (bind_at from row-30),
  bulges over glans, hem y=840.20mm (glans anchor 840.62 → 0.42mm below).
  Vertical thickness 0.4mm. 1628 tris / 816 verts, closed genus-0 2-manifold,
  χ=2, 0 boundary; nearest sheet vertex 0.19mm; root 0.05mm above sheet.
- SI 0 (shell×shell 0, shell×sheet 0, sheet×sheet 0).
- Topology now components 2 (annulus+shell), loops [560,42], winding 0.
  Gate honestly updated: components 1 or 2; extra component must be exactly
  one closed 2-manifold genus-0 shell, appends only.
- New active gate `built_mesh_hood_shell_is_a_thin_draped_leaf_with_a_real_underside`
  (width ≤0.007h, hem ≤ glans, back-facing ≥1mm², front≥back, root ≤0.5mm).
- Overhang unchanged 19.22mm²/19.15mm²; depth/minora unchanged; 17 active mesh gates.
- Visual: rounded-U bonnet/cap with rolled hem, underside visible, no SI, no
  cat ears, no seam holes. Caveat: closed front hides glans straight-on and it
  is a smooth rounded cap, not a final asymmetric leaf hood. Still NOT
  accepted.

### Perineum pass 4 (`b6309387`)
- `PerineumBed::build` shaped front window: midline |x|<8mm keeps zmax 78mm,
  lateral front zmax 40mm. Rest bed↔body seam crossings **0** (was 2); Walk
  0.3s 2→1 (not gated). New active gate
  `perineum_bed_has_no_rest_seam_crossings_with_kept_body`; perineum 6 pass.
- New public `foreplay_anatomy::pelvic_system::anal_intro_center(...)` =
  corrected external anus. DECISION recorded: tet an0→anal_intro_center, an1
  re-aim, quadrant pull follow — NOT executed. Funnel still closed; tet
  anchor unchanged; pucker faint; no new render for pucker.
- Docs: anus-perineum-bed-pass-4.md.

### Fresh composed render set
`docs/people/figures/vulva/compose2-*.png` (21 captures from current tree).
`compose2-vr14-closeup-front.png` still shows a cap-like hood, lumpy plates,
large lower skirt. Visual acceptance remains open.

## Pending gates (honest)
- 26 unreferenced verts
- 165/336 collar backfaces
- legacy external-anus gate anchored to old tet centroid (separate new anus
  gates pass)
- global row max off-axis
- neutral aperture 10.42×1.27mm
- 1 Walk perineum seam crossing not gated

## Next steps
1. Hood shape: turn rounded cap into asymmetric thin leaf/drape; preserve
   active closed-shell gate; avoid cover/glans occlusion.
2. Layer broad tonal plates / lumpy shading — separate from bind hypothesis
   (falsified). Could be real local geometry; inspect.
3. Tet anchor contract move and pucker strength + fresh render.
4. 26 unused verts/backfaces/neutral slit if time.
5. Overall acceptance still not met; report honest.

## Notes
- Bind-frame continuity was falsified last round; do not revisit without new
  measurement. The visibility fix is the real fix.
- Keep gates after merges: absolute overhang gate was once lost; check by name.
