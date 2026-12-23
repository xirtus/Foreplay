# Genny anatomy — round 3 handoff (2026-12-23)

## Branch state — read this first

- **Main integration (green, visually old):**
  `origin/codex/genny-anatomy-integrated` @ **90b8ae50**.
  This includes the latest Claude people work (master through the built-in
  athletic man / face-mix / V-shaped men / wrist / limb-form changes plus the
  o3j007 branch) and the previous verified anatomy/gates. It does **not**
  include the registered vulva unless explicitly cherry-picked.
- **Registered candidate (numerically gate-green, visually NOT accepted):**
  `origin/codex/genny-anatomy-registered-wip` (tip includes this doc).
  It carries the corrected Y/Z placement, the registered geometry fixes, the
  rebaselined gates, and the rejected visual attempt evidence. The remote
  branch name says WIP for a reason.
- Current source tip of the candidate was built on the master-merge branch;
  see `git log` for the exact tip (parent 24cba690 adds the rejected pass-20
  docs).

## What is true now on the registered candidate

The default `Person::new` path now runs:

1. PCHIP Y registration: glans row `t=-0.0007`, introitus `-0.0019`,
   fourchette `-0.0034`, grid bottom `-0.004328 h`. The old 18 mm geometry is
   mapped through `vulva_shape_t`.
2. `crotch::resurface_front` anterior recess (flat x plateau + two-row linear
   y ramp) and `Person::rebuild_pelvic()`.
3. Feathered row-only z registration (`vulva_z_shift`, now 0 at the grid rim).
4. Re-derived aperture and canal: `VULVA_APERTURE_RY_H=.00037`,
   `FEMALE_CANAL_INTRO_OFFSET_Y=-.0019`, Z ≈ −.001899; `apex` moved to
   (0.03246, −0.005963) so the canal axis is near-vertical and fits the cut.

Measured:
- glans y .84065 z .07044 (dy +.03, dz +.06 mm); introitus .83851/.06852
  (−.11, −.37); fourchette .83601/.06471 (−.12, −.05).
- depth at calibrated shape knots 6.67 / 4.45 / 1.80 / 8.30 mm (targets
  6.7 / 4.4 / 1.7 / 8.0 ±.35), midline row max in the central band.
- state: aperture area/normal ratio 3.61×, loop 560+42 → 560+82; throat
  flare height 1.079× (was 2.96), width 1.079× (was 1.66). New active gate
  `built_mesh_aperture_is_open_behind_the_slit` → straight-back ray 5.4 mm
  (host-only 1.8), >2× aperture height 1.23 mm; topological cut real.
- people 29/29; `vulva_mesh_measure` 12 active pass / 9 pending fail with
  evidence; pelvic pose 2/2 after the host-frame inversion metric and
  footprint-relative wrapped-follow bound; crotch front/resurface 2/2; lib
  14 pass / 2 ignored.
- pending honest gaps include: 298 self-intersections, 26 unreferenced verts,
  54 winding edges, 74 collar backfaces, global row max off-axis, no minora
  ridge, no overhang (0.43 mm² / 0.1% vs target), no external anus, neutral
  seam 10.47 mm wide (target ≤1.5), etc in `docs/people/vulva-gate-audit-17.md`.

## The remaining blocker — visual, not numeric

Default renders `docs/people/figures/vulva/reg-vr14-*.png` show a **short
central cone on a blocky rectangular recessed bench**. This is NOT accepted.

Tried and rejected (code reverted): pass20 rebuilt the scalar field in the
registered frame with a separable gaussian anterior dish. All gates stayed
green but the bench remained (the MHR anterior body has no vertex rows between
t≈−.0035 and +.0085 and only ~6 columns), and the new taller mound tore the
snapped introitus rim. See `docs/people/vulva-sculpt-pass-20.md` and
`rejected-r20-*.png`.

**Recommended next step, in order:**
1. **Local anterior body subdivision / owned quad patch.** Add actual new rows
   and columns (and weights/binds) around the vulva bed, so the recess can
   transition continuously. The body is a closed manifold; do not just cut a
   hole. This is the prerequisite for every smooth shape.
2. Rebuild the mound field in the registered frame together with a new
   aperture-rim handling: boundary z must come from the local field, not the
   old global linear snap; otherwise the rim tears.
3. Add explicit thin hood/minora shells (true undercut) on the new base;
   require zero self-intersections / seam cuts done properly.
4. Retune depth only after the above; keep active gates green.

## Can Claude/user help?

Yes, on the body lane:
- Local **anterior body subdivision** must live in the body/rig Basis. Claude
  can add rows/columns around the vulva bed while preserving rig weights,
  anchors, and the body silhouette. This is the critical unblock.
- The current person path needs registered `Person::new` changes (above); if
  Claude edits body weight/basis code, coordinate with the anatomy branch.
- Full-body silhouette still fails 0/6 vs 0.99 after keep-head; face shape
  after wrap fails 5/6. These remain separate and documented in the previous
  handoff / `body-wrap-gate*.md`.
- User decision: accept a local body surface change to host the reference
  vulva? The cost so far is ~0.1–0.2% silhouette in the crotch, which is
  measured; the alternative is leaving the vulva mislocated.

## Key files/branches

- `codex/genny-anatomy-integrated` @ 90b8ae50 — latest verified Claude work,
  old vulva placement, safe baseline.
- `codex/genny-anatomy-registered-wip` — registered candidate + this handoff.
- `codex/genny-registered-sculpt` @ 2f8517d4 — rejected visual attempt docs.
- `codex/genny-vulva-registration` — geometry history; latest 48afe/33b0/b488.
- `docs/people/vulva-registration-pass-2.md`, `vulva-gate-audit-17.md`,
  `vulva-sculpt-pass-20.md`, `vulva-pose-coupling.md`,
  `crotch-resurfacing-pass-2.md`.
- Active gate files: `crates/foreplay-people/tests/vulva_mesh_measure.rs`,
  `pelvic_pose_coupling_gate.rs`, `crotch_front_resurface_gate.rs`,
  `crotch_resurface_gate.rs`.
