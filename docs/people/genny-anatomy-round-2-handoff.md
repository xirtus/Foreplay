# Genny anatomy — round 2 handoff (2026-12-23)

Integration checkpoint: `origin/codex/genny-anatomy-integrated` @ **fdf43234**.
This round integrated Claude's latest Genny work and produced a much stricter
truth about both the body/face lane and the vulva.

## Integrated and verified

- Merged `origin/master` (through 2026-12-23 12:24 UTC) including Claude's
  `grip`, `astride` and `wardrobe`/tailored-clothes Genny changes. Merged the
  local `codex/genny-master-merge` line with the earlier o3j007 work
  (`Wrap: keep our own hands`, `real calf muscles…`, face warps, etc.).
- **Vulva pass 17/18** (`a308479e`, `3f981398`): replaced the twin-ridge scalar
  with a single central mound plus ±4 mm grooves, fixed the global row-max
  (the midline is the row maximum) and restored thin minora lips. Measured
  depth 6.60/4.38/1.73/8.05 mm vs reference 6.7/4.4/1.7/8.0 at z 0/+4/+8/−4.
- **Vulva pass 19** (`03d4fc86`): `PelvicState` now really scales the cut and
  throat — neutral seam 10.47×6.64 mm → open 19.90×12.61 mm (area ×3.61);
  boundary loop 58→110 aperture vertices. Throat flare 1.66×→1.08× cut; the
  bright 17.4 mm disc is reduced to a dark/contracted throat. Collar jaggedness
  and the neutral hole size remain open.
- **Pose/skin coupling** (`51efdd44`, `d8de6133`): the host skin the vulva
  layer rides is pinned to the sacrum (only 73–80 host vertices / 0.4%;
  wrapped 79–90). Before: hip flex45 inverted 544/38440 layer triangles and
  stretched edges to 8.4×; Walk/Run inverted thousands. After: all 5 hip poses
  plus 16 Walk/Run phases have 0 inverted layer triangles, stretch p95 1.00,
  max ~1.01, aperture unchanged. Pubic landmark follows the wrap (`add_rest_offsets`)
  so all six fitted body+.wrap presets build; our wrapped preset gate passes.
  Remaining: shield-border crease stretch (adjacent host triangles p95 2.17×),
  whole-body skeleton rest/pivots still not refit after wrap, no GPU tissue
  pose gate, male layer not pose-gated.
- **Boundary/gate truth**: the old `female_rim_is_flush` assertion (560) was
  already failing at accepted pass-12 `2602736d`; the real boundary is 560
  grid perimeter + a 58-vertex open throat ring. Fixed structurally.
  The pose gate and pass-19 state tests now assert the actual two boundary
  loops and state-driven opening.
- **Multi-view visual metrology** (`a1a952fe` + addenda, `vulva-review-14`):
  calibrated tight reference re-renders (outside repo), 15 current renders,
  `vr14-measurements.json`. Reference is a **single central mound** (midline
  +2.8 mm at z=0, ±4 mm grooves 3.9 mm recessed), not the old twin-ridge
  shape. Old 6.8×13.66‰ “clit envelope” was the whole clitoral group bbox, not
  the hood. Pass 17/18 is a conditional GO as scalar base; not final anatomy.
- **Crotch resurface enabler** (`29216912`): `Person::resurface_crotch()` (11
  fixed midline seeds, y only) lifts fourchette / perineal body / anus core to
  within 0.90 / 0.76 / 2.03 mm of skin (was 7.8 / 41.0 / 74.5 mm inside),
  zero new crotch-zone self-intersections, silhouette front IoU 0.99884/side
  1.0, topology unchanged. It is **opt-in, not wired into `Person::new`**; the
  floor is only ±5 mm (reference strip is ±12–15 mm).
- **Claude final gate** (`f76b90e6`, `291e850f`): six fresh 8-pass
  keep_head+keep_hands presets + reproducible `genny_body_gate` and
  `genny_face_gate`, body wrap check, exact JSON/MD scoreboards. Wrapped
  preset introitus restored (Vicky 19679 verts, Mandy 19667, Nicole 19655).

## Verified test status at the checkpoint

- `foreplay-people --lib`: 13 passed, 2 ignored.
- `people`: 26/26 passed.
- `vulva_mesh_measure`: 10 active passed, 9 **pending** (#[ignore]) with measured
  failures recorded (not silently hidden).
- `pelvic_pose_coupling_gate`: 2/2 passed; `crotch_resurface_gate` 2/2 passed.
- Gate audit report: [vulva-gate-audit-15.md](vulva-gate-audit-15.md).
- Full 6-reference body/face gate: [body-wrap-gate.md](body-wrap-gate.md) and
  [body-wrap-gate-faces.json](body-wrap-gate-faces.json) — see below.

## Honest body/face result after the newest code

- **Full-body silhouette (keep_head+keep_hands): 0/6 pass ≥0.99.** mean/min:
  Vicky .98941/.98700, Mandy .99069/.98906, Nicole .98957/.98722,
  Jason .98987/.98634, James .98950/.98506, Halloween .98503/.97934.
- **Body-only (<.88 stature): 5/6 pass**, means .99135–.99389; Nicole's worst
  view .98818 fails. Surface symmetric mean 1.47–4.10 mm; tails up to p95
  29.1 mm (Jason) and max 63.2 mm.
- **Face 99.21–99.43% was never reproducible**: the same evaluator on the
  original e1776f3d preset gives Vicky RMS 1.224 mm → 98.77%, not the recorded
  0.862 mm → 99.21%. Current wrapped presets fail shape gate 5/6 (85.3–95.8%
  likeness); turning wrap off gives 99.1–99.3% for four of five. keep_head
  whole-head move/grow currently distorts the face and must be fixed.

## Still not achieved / biggest blockers

1. **Correct anatomical placement is blocked by the current body surface.**
   Reference geometry (Vicky, mm above feet; from calibrated 3D vertex groups):
   glans y≈895.9 z=+50.5; introitus 893.8/+48.9; fourchette 891.2/+44.5;
   perineal body ~901.2/+6.8; anus core 911.1/−30.9 (H=1772.7). So glans→
   fourchette is only 2.6‰ tall (ours 18.4‰), and the anus is ~81 mm BEHIND the
   glans and ~20 mm above the fourchette: the perineum wraps under and up.
   Our glans is ~23 mm low, anus ~87 mm low. The desired Y/Z points lie inside
   the closed MHR crotch body: at y .8362/.845/.8544 front skin is
   z .0748/.0801/.0855; fourchette target .065 is 9.8 mm behind front.
   `resurface_crotch` solves the underside arc only with a ±5 mm fold; the
   anterior skin still needs a body-lane recess/carve (10–14 mm) so the vulva
   can sit at the correct z. **Claude/user help wanted here**: reshape or
   refit the anterior/under crotch surface from the full reference (the
   cleaned FPMs had dropped genital triangles), or accept the 10–14 mm
   forward Z. `codex/genny-vulva-registration` WIP `1dc54ea6` implements the Y
   map + canon aperture move and confirms the blocker: Y anchors hit, Z stays
   too far forward; its gates/throat are not updated, so it is NOT merged.
2. **Undercut still missing.** 0 mm² double hit / ~0.1% back-facing clit
   window vs reference 18.9 mm² double hit / 33.1% back-facing. Both prior
   folded hood shells were rejected (large cowl/capsule; pass14b seam hole
   regressed). A small welded, non-self-intersecting shell on the now-correct
   scalar mound is the next attempt, after re-registration.
3. **Topology defects still open** (pending gates): 126 unreferenced vertices,
   116 winding-inconsistent interior edges, 149 self-intersecting triangle
   pairs at collar/throat, 60 collar/throat back-facing triangles, neutral
   aperture 10.47×6.64 mm (reference closed slit ≤1.5 mm), global row max at
   majora shoulder for 13/14 rows, minora geometric ridge only 1.45‰ (needs
   9–9.6‰ thin lips).
4. **External anus/perineum not present** in the accepted layer. The first
   perineal patch was rejected (wrong low anchor, pale patch seam); after
   corrected 3D, pure overlay is impossible because the target is inside the
   body. It needs the crotch surface fix + a posterior/underside strip, not a
   front height field.
5. Full-body silhouette 0/6 and wrapped face distortion remain Claude-lane
   blockers.

## Useful files / branches

- Integrated verified tip: `codex/genny-anatomy-integrated` @ fdf43234.
- WIP not merged: `codex/genny-vulva-registration` @ 1dc54ea6 (Y re-registration).
- Reports: `vulva-visual-review-14.md`, `vulva-gate-audit-15.md`,
  `vulva-pose-coupling.md`, `crotch-resurfacing-pass-1.md`,
  `body-wrap-gate.md`, `body-wrap-gate-faces.json`, `vulva-shape-pass-17/18/19.md`.
- Gate code: `crates/foreplay-people/tests/vulva_mesh_measure.rs`,
  `pelvic_pose_coupling_gate.rs`, `crotch_resurface_gate.rs`,
  `crates/foreplay-people/src/crotch.rs`.
- Reference high-res review renders live outside the repo under
  `/Users/xmacbookm5/Projects/deluxeSoftware/genny-anatomy-proof/vulva-review-14/`
  (not for redistribution, not committed).
