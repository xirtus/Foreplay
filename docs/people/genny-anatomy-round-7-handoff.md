# Genny anatomy — round 7 handoff (2026-12-23)

## Branches / current tip

- **Main integration (last verified, pre-registration vulva):**
  `origin/codex/genny-anatomy-integrated` @ `90b8ae50`.
- **Registered candidate — superset-green, visual still NOT accepted:**
  `origin/codex/genny-anatomy-registered-wip` @ **a8373550**
  (branch `codex/genny-vulva-compose`; merge of latest master + collar +
  zero-SI topology + tapered hood + perineum pass 3).
- Additional preserved refs: `codex/genny-vulva-latest-master` @ 952acca7
  (before hood/perineum composition), `codex/genny-vulva-undercut-3` @
  748b5779, `codex/genny-vulva-topology-2` @ 26ab36e6,
  `codex/genny-vulva-perineum-3` @ 07bcbd09.

## What is composed at a8373550

- **Latest Claude master merged** (origin/master d93b0b24, 86 incoming commits;
  wrists on joints, Runway body, V-shaped men, clothing etc). Conflicts resolved
  keeping all branch anatomy modules and tests; anatomy source files are
  byte-identical to pre-merge candidate. `cargo check` OK, lib 27 pass, people 30.
- **Spike-free introitus collar** (542a0584/20834ea8): seam-following skirt,
  planar mid ring, 0.649x station-1 ring; SI 275→18 and spikes gone.
  People gate restated to the real new contract (42-vert ring, scaled
  station-1, centred on canal axis).
- **Zero self-intersections** (`26ab36e6`, topology pass 2): skirt z is flat;
  twist quad split on shorter diagonal. SI 18→**0**, gate
  `built_layer_has_no_self_intersections` active. **15 active mesh gates**.
- **Tapered, phase-arched hood** (`748b5779`, undercut pass 3): same-sheet
  y-wave, bell taper + phase arch. double-hit 19.28mm² / back-facing 19.15mm²
  (vr14 18.88), active overhang gate passes; SI stays 0 after composition.
  Visual: modest improvement from flat shelf but still a fold above the glans,
  not a true drape. Minora not built.
- **Perineum/anus pass 3** (`07bcbd09`): dense posterior bed; rest SI 0 after
  pass 2; Walk SI 1521→0 via host-weight pin to sacrum; anus gate 5 active
  pass; stronger pucker. Window widened to 24mm. One residual rest crossing
  remains (not gate-counted; in doc); tet anchor still old and needs +104.13mm
  y / −27.77mm z move; funnel is closed, visual pucker still faint.
- **Overhang gate re-applied** after discovering it had been dropped by the
  preset-tune rewrite: a9c28755 cherry-picks 0b042eb6 (absolute world-space
  sampling). Active gate now passes with the hood.
- **New composed renders:** docs/people/figures/vulva/compose1-*.png
  (all 21 current captures; `compose1-vr14-closeup-front.png` etc).

## Verification on a8373550

- `cargo test -p foreplay-people --lib` → 27 pass / 2 ignored.
- people → 30 pass.
- vulva_mesh_measure → **15 pass / 6 pending ignored** (zero-SI, overhang,
  winding active now).
- pelvic_pose_coupling 2; skin_bed_seam 1; crotch_front 2; crotch 2;
  perineum_anus_gate 5; grip 1.

## Visual verdict (still not accepted)

The composed close-up (`compose1-vr14-closeup-front.png`) still shows blotchy
faceted shading around the introitus/perineum, a flap-like hood above the
glans, no thin minora free edges, and a relatively prominent lower rectangular
skirt. It is not yet a natural vulva render. No claim of acceptance.

## Remaining honest pending gates

- 26 unreferenced verts (cut-away grid verts; compaction needs exported map)
- 165/336 back-facing collar/throat detail tris (sign split likely real funnel)
- global row max off-axis 3–4/7
- neutral aperture 10.42×1.27 mm (not a closed slit ≤1.5mm)
- minora ridge missing
- legacy external-anus pending gate anchored to old tet centroid (new anus
  gate passes separately; moving tet anchor is a contract decision)

## Next steps

1. Visual acceptance remains the goal; compose hood needs an actual drape with
   tapered free edge (not a shelf) and thin minora folds; avoid making shading
   blotchy.
2. Resolve the one residual perineum rest crossing and move the tet anchor
   contract; make pucker readable at natural scale.
3. Clean pending topology (backfacing detail, unrefs) without breaking active.
4. Keep the latest-master merged; 30 people tests pass.

## Notes

- The earlier candidate's absolute overhang gate was accidentally lost by a
  preset-tune test rewrite; now re-applied. Verify gates by name after merges.
- `codex/genny-vulva-perineum-bed`/`perineum-2`/`perineum-3` history contains
  the perineum gate and dense-bed design (docs `anus-perineum-bed-pass-1..3`).
- All docs/renders are under docs/people; no reference assets in repo.
