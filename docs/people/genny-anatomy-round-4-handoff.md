# Genny anatomy — round 4 handoff (2026-12-23)

## Branches

- **Main integration (last verified, pre-registration vulva):**
  `origin/codex/genny-anatomy-integrated` @ `90b8ae50`. Includes the latest
  Claude people work (through the V-shaped men / built-in athletic man /
  limb-form changes and o3j007). It does not include the registered vulva.
- **Registered candidate (all active gates green, visual still not accepted):**
  `origin/codex/genny-anatomy-registered-wip` @ `cc8a7f09` (this branch).
- Scratch/ancestor: `vulva-refpreset-bed-test` @ cc8a7f09 (same tree);
  `codex/genny-vulva-reference-preset` @ db9647ba (preset before bed);
  `codex/genny-vulva-bed-patch` @ 89728982 (bed before preset merge).
- Rejected visual attempt record: `vulva-sculpt-pass-20.md` (code reverted).

## What changed this round

### Reference-trained numeric vulva preset
- Added numeric frontal-relief presets from the authorised friend-made
  references: `crates/foreplay-people/data/vulva_preset_{vicky,mandy,nicole}.i16`
  (121×161 int16 LE, ~39 KB each), `vulva_preset.json`, and
  `crates/foreplay-people/src/vulva_preset.rs` (bilinear, feather border,
  RELIEF_GAIN 2.46). No mesh, topology, texture or image bytes are stored.
  Training provenance: friend-made references, authorised by user; numeric
  data only.
- Mapping: x/h −0.013..0.013, t_row=(y/H_ref)−0.50607, rows t 0.494..0.526.
  Vicky/Mandy/Nicole aligned to common clit-group centre 0.508905 H.
- Smoothed maps sigma 2.0 grid samples (~0.77 mm) and re-quantised. Anchors
  hold. Removed pass-17 mound/minora/glans scalar terms; kept cushion, mons,
  majora, sulcus, vestibule. Added registered-frame introitus/fourchette settle
  and retuned meatus pit.
- Added a real reference-profile gate in `vulva_preset.rs`; recorded honest
  disagreement: smoothed preset vs vr14 depth table at z0/+4/+8/−4 mm =
  4.13/−1.25/−6.38/6.70 mm vs 6.7/4.4/1.7/8.0 (upper 2 rows differ in sign).
  `pending_extracted_preset_matches_the_visual_review_depth_table` is [ignore].
- Commits: `a4a4051d`, `6ac5433a`, `db9647ba`.

### Dense skin-bed patch (C1)
- `crates/foreplay-people/src/skin_bed.rs`: 56 contiguous anterior body triangles
  (|x|<0.036h, t −0.016..0.028), barycentric 8×8 subdivided → 1897 verts /
  3584 tris, welded boundary, per-vertex host binds. C∞ thin-plate-spline
  `surface_z` sampled by both bed and vulva layer; the dense bed is the subset
  of body skin around the vulva bed. Bench/rectangular step eliminated at bed
  level; double-hit/facet shading removed.
- `crotch::front_recess_amount` factored to derive the smooth dish. Aperture
  rim theta is now equal-arc-length around the eccentric oval plus 3% radial
  scallop (fixes a 1.50 m near-degenerate triangle). DZ retuned
  [−4.73,+1.98,−1.79] mm → anchors within ~0.1 mm.
- `Person::mesh` hides bed.hidden, recomputes normals and appends the bed.
  `Person::add_rest_offsets` reflows it. `skin_bed_seam_gate`: boundary verts
  lie exactly on host edges (posed too), all hidden triangles are covered.
- `SkinBed::build` now grows the hidden block a ring at a time until no
  boundary vertex is recessed (fixes preset recipes such as woman(1,1.68,59)).
- Merged with preset (`fa6a17c0`, `cc8a7f09`).

### Gates on the combined candidate (all active green)
- lib 17 passed / 2 ignored; people 29; vulva_mesh_measure 12 active pass / 9
  pending ignored; pose coupling 2; crotch_front 2; crotch 2; skin_bed_seam 1;
  grip 1.
- Active depth gate: 6.65 / 4.41 / 1.77 / 8.28 mm (target ±.35), row max at
  col 60. Anchors glans dz −.01, introitus +.02, fourchette −.11 mm.
- Known pre-existing unrelated: `likeness::a_whole_person_is_read_off_a_model`
  (preset text round-trip differs by a `face` line) fails on both parents.

## Visual verdict — still not accepted

Current renders: `docs/people/figures/vulva/rpbed1-*.png` (combined), also
`rp2-vr14-*` (preset only) and `bed2-*` (bed only).
Combined result: bench gone at bed level, smooth C1 relief, but the relief
reads as **two bulbous upper lobes over a wrinkled column**, with low flat
blade-like flanking ridges. It does not yet read as a natural vulva (no
convincing hood/minora undercut, no distinct soft free edges). This is
explicitly not final. Other pending gates remain: 298 self-intersecting pairs,
26 unreferenced vertices, 54 winding edges, 74 collar backfaces, global row
max not midline on 6/7 shape rows, no external anus, neutral aperture 10.47mm
wide, overhang 0.43 mm² / 0.1%, etc (`docs/people/vulva-gate-audit-17.md`).

## Next steps

1. Tune the **reference preset visually** now that the bench is gone: the
   current `rpbed1` is the best base. Compare against the calibrated tight
   reference renders at high resolution; likely need cavity/lower-relief
   handling (the vr14 depth table used 12mm-box high-pass vs raw envelope
   extract) and proper smoothing of the preset field. Regenerate maps via a
   cavity-aware extraction; do not use the depth table as a hard target
   without resolving its known sign disagreement.
2. Add actual **hood/minora undercut geometry** (thin free edges) on the dense
   bed. Both prior scalar and shell attempts failed; the dense C1 bed now makes
   a small welded shell feasible.
3. Restore an **external anus/perineum** using the corrected posterior arc;
   previous front height-field patch was rejected. The bed patch may be reused
   for the perineal side if its window is extended.
4. Fix the remaining topology defects (self-intersections, winding, unused
   verts, backfaces) via local bed/rim topology; update gate audit.
5. Claude-lane (separate): full-body silhouette 0/6 ≥.99, wrapped face shape
   fails 5/6, and body-only worst view .988. See `body-wrap-gate.md` at the
   main integration branch.

## Can Claude/user help?

- The immediate next unblock is no longer a body-lane change: the local C1
  bed removes the earlier "need body subdivision" blocker. Remaining anatomy is
  procedural shape/topology work in the pelvic slice.
- Claude could still help with: (a) full-body/face fidelity after keep_head,
  (b) agreeing a local crotch surface change as part of body fit (already
  applied on registered candidate), (c) later if the dense bed needs its own
  rig weights/basis entries to survive other tooling.
- User decision if any: accept a ~0.2% crotch silhouette change / dense local
  patch as the price of correct vulva placement. (Front silhouette measured
  0.99884 by the earlier crotch patch.)
