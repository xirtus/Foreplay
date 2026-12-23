# Genny anatomy — round 9 handoff (2026-12-23)

## Current candidate

- **`origin/codex/genny-anatomy-registered-wip`** -> this doc's commit (parent
  **b8b9427f**): composed candidate + minora + visibility fix + negative docs.
- Safe integration branch: `origin/codex/genny-anatomy-integrated` @ 90b8ae50.
- Active gates at b8b9427f: lib 27 pass/2 ignored, people 30, vulva_mesh_measure
  16 pass/5 pending, perineum 5, pose 2, skin_bed_seam 1, crotch 4,
  vulva_layer_occlusion_gate 2 (new).

## What landed this round

### Visibility fix (`97eaf457`) — duplicate surfaces
- New `PelvicAnatomy::occluded_triangles()`: x-binned front-depth/xy footprint
  over the 121×161 sheet only (collar/throat excluded). A body/bed triangle is
  hidden only if its whole xy projection is covered by sheet triangles and its
  z is inside an 18mm front-side depth window; whole-triangle-only avoids
  holes; posterior skin (≥22mm behind) and perineum bed unaffected.
- `Person::mesh` now applies it to coarse Basis tris and anterior SkinBed (the
  bed normal/append mask + vulva_review scene mirror it). Existing aperture
  hiding still keeps the introitus open. No geometry/topology/weights/pose
  changed.
- New active gate `vulva_layer_occlusion_gate` (2 pass): 9,597 core rays,
  duplicates 1,768→0; holes 0→0; 13,963 outside-footprint samples still
  covered; perineum bed 0 occluded; 0 aperture overlap.
- Census: layer-won px with another surface <1mm 44.0%→14.6%; both surfaces
  <1mm 18.2%→6.2%; layer-won 189,750→198,107; hidden 1,318/3,584 anterior-bed
  tris; 16 coarse-body tris already hidden. 147,572 closeup pixels changed
  (7.5%). Renders docs/people/figures/vulva/vis1/*; before/after
  `vis1-closeup-before-after.png`.
- Residual: duplicates remain in a ≤14mm footprint boundary band (straddling
  triangles cannot be whole-hidden without holes). Needs clipping/subdivision
  or renderer-level clip later. Layer's own broad tonal plates remain.

### Bind-frame continuity — negative result (5b1d7481, docs only)
`docs/people/vulva-bind-continuity-pass-1.md`: the audit's claim that
26-anchor host-frame boundaries cause the blocks is NOT supported by geometry
measurement. True layer-only render (VR_LAYER_ONLY) has no edge step at audit
columns 364/567/833/1040 (mean |Δlum|/col .15/.10/.36/.17 vs neighbours
.15/.16/.12/.13); host-bound region is rigid in hip_flex45 (all edge ratios
1.000) so a blended frame is a no-op. Rest dihedral at anchor boundaries p95
20.69° vs non-boundary 17.77°, dominated by designed folds. Blending host
frames broke pose strip/area gates (p95 1.095, area .43–1.97) and was reverted.
The blocks were the bed/base showing through — fixed by visibility.
Residual: row120 10.6° slope jump at bed-patch edge (fade bed_delta ~1mm).

### Hood drape pass 4 — rejected (d41fcc1c, docs only)
`docs/people/vulva-hood-drape-pass-4.md`: 60+ probes; lowering rows after
topology-2+minora still fails (SI 64–112 for lower windows); deepening the
existing y-wave: AMP4 no-SI but same shape; AMP5–7 SI0 but minora span gate
falls below 9.0‰; AMP8–13 SI grows; AMP13 drapes (164.8/180.8mm²) but the
minora centreline lift at row 54 creates SI unless skipped, and skipping breaks
the z+8 depth gate. Visual of any SI-free drape is a fluted curtain, not a
hood. Conclusion: same-sheet y-wave is boxed in by depth↔minora↔SI: needs a
separate hood shell with free-edge loop.

## Next steps

1. Boundary-band duplicate coverage: clipping/subdivision of footprint
   boundary triangles (or renderer-level z-order), keeping the occlusion gate.
2. Hood as a separate free-edge shell (not a deeper y-wave); small, welded,
   actual drape over glans; must preserve SI0, overhang, minora, depth.
3. Residual row120 bed-edge C1 kink: fade bed_delta ~1mm.
4. Perineum: 1 residual rest seam crossing; tet anchor old; pucker faint.
5. Pending gates: 26 unused verts, 165/336 collar backfaces, legacy anus gate
   (old tet centroid), global row max, neutral slit 10.42×1.27mm.

## Known unrelated failures (pre-existing on clean HEAD)
`likeness::a_whole_person_is_read_off_a_model` (duplicate `face =` line in
serialised preset) and muscles heavy_man/woman/slim_man (muscles.rs:93).
