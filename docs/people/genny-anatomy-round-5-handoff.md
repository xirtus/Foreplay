# Genny anatomy — round 5 handoff (2026-12-23)

## Branches

- **Main integration (last verified; pre-registration vulva):**
  `origin/codex/genny-anatomy-integrated` @ `90b8ae50`.
- **Registered candidate (all active gates green, visual NOT accepted):**
  `origin/codex/genny-anatomy-registered-wip` @ `547f6d81` (this branch;
  `codex/genny-vulva-next`, based on candidate `63937166`).
- Unmerged WIP branches:
  - `codex/genny-vulva-perineum-bed` @ `2d092b4f` — dense posterior/anus bed,
    active gates green, but **57,784 self-intersections** and not visual;
    tet anchor contract change (Δy +104 mm, Δz −27.8 mm) not yet made.
  - `codex/genny-vulva-undercut` @ `e54b9756` — rejected docs only (code
    reverted); same-sheet roll was a boxy cowl + +231 intersections.
  - `codex/genny-vulva-preset-tune` @ `5e8bb366` — integrated (see below).
  - `codex/genny-vulva-topology` @ `267ee2be` — integrated, plus re-applied
    winding fix after preset re-extraction (`547f6d81`).
  - `codex/genny-gate-audit-5` @ `0b042eb6` — integrated.
  - `codex/genny-vulva-bed-patch` @ `89728982`;
    `vulva-refpreset-bed-test` @ `63937166` — combined preset+bed base.

## What changed this round

### Signed reference preset fix — the "two lobes" were a bug
Old extraction computed the 12 mm box mean with NaN holes included in the
denominator, lowering the mean near holes → spurious +10–13 mm residuals at
x≈±4–6 mm. Fixed using outer-surface-only valid mask, harmonic hole fill,
mirror, full-box mean, **signed** residual (no max(R,0) clamp), σ1.0 gaussian,
signed int16 maps, RELIEF_GAIN 1.45. Depth table rewritten against calibrated
vr14 targets; anchors hold:
- built vs calibrated depth 6.7/4.4/1.7/8.0 → **7.07 / 4.63 / 1.94 / 7.93**.
- glans z .07037, introitus .06895, fourchette .06475 (dz −.01/+.06/−.01 mm).
- Vicky H=.513 reproduces the box-mean bug fixture.
- `VULVA_APERTURE` etc all active gates remain green; 13 active mesh gates.
- Station-1 throat ring z scaled by kscale 0.649 (same as x/y).

### Topology
- `orient_layer_consistently()` BFS from the +z height-field sheet: interior
  winding inconsistency 48 → **0** (was 54 in older audit). Gate unignored and
  active (`built_layer_winding_is_consistent`).
- Re-applied after preset re-extraction (cherry-pick had dropped it); verified
  0 again at final HEAD.
- Persistent pending: **136 self-intersections** (not the stale 298; those
  are grid×throat ring crossings), 26 unreferenced verts, 126 collar/throat
  backfaces (the coherent winding exposes them), global row max off-axis 4/7,
  neutral aperture 10.42mm wide, no minora ridge/overhang/anus.
- Root cause of self-intersections/backfaces: throat rings are x–z
  cross-sections poking through the front height sheet; needs throat-plane
  redesign. `built_mesh_introitus_is_a_real_open_tube_aligned_to_the_canal`
  pins the deepest-ring centre to the canal axis, so this is a geometry
  decision, not a quick flip.

### Overhang gate redefined to achievable absolute areas
- World-space regular sampling at 0.12 mm pitch in the clit window; double-hit
  needs ≤6 mm gap; target ≥8 mm² (vr14: 18.88/18.49/22.88 mm²). Back-facing =
  absolute projected XY area ≥1 mm². Retired the impossible ≥20%-of-window
  rule (window is 5602 grid tris vs vr14 1665; 20% = ~1120 tris ≈122 mm²).
- Current: double-hit 0.03 mm² (2 samples), back-facing 0.04 mm² (1 tri).
  Gate still fails honestly; no undercut yet.

## Visual verdict — still not accepted

Renders: `docs/people/figures/vulva/rpbed2-*.png` (this integrated branch).
The twin upper lobes and straight cone are gone — now a **single soft central
mound with recessed ±4 mm grooves**, much less wrinkled. Still wrong:
1. **Two brown "rabbit-ear" collar spikes** at the introitus (station-0 throat
   ring pinned to canal first ring pokes above the lower introitus valley;
   z-scaling st1 shortened them but didn't remove them).
2. Residual horizontal creasing/faceting across the mound.
3. Still a pure height field: 0 back-facing clit-window triangles, no hood /
   minora undercut; no external anus.
4. Big rectangular layer skirt remains at the periphery.
5. Pending gates above remain (self-intersections, backfaces, etc.).

### Undercut attempt (rejected)
Same-sheet rolled hood tuck (no new verts/topology): 168.7 mm² double-hit but
only 6.5% back-facing vs impossible 20%; 298→529 intersections; render was a
hard rectangular cowl. Code reverted. Doc `vulva-undercut-pass-1.md`; patch
saved under docs scratch. Next: taper section with |x| instead of scaling
displacement, sequential forward trace, much narrower hood; now the overhang
gate is absolute so a small hood can pass.

### Posterior perineum WIP (not merged!)
`codex/genny-vulva-perineum-bed` @ 2d092b4f adds a dense posterior bed +
anus pore/pucker at the corrected arc (0, .8544245, −.006000), 18.3 mm above
and 71 mm behind fourchette, 5mm deep funnel, raphe. Active gates green but
57,784 self-intersections (near-vertical xz fold), visuals harsh; tet anchor
still at old −.055h and must move Δy +104.13mm / Δz −27.77mm. It also fixed a
latent Person::mesh seam-index→basis-triangle mapping bug (keep that if reused).

## Next steps

1. **Fix the two collar spikes** (station-0 ring pinned to canal first ring):
   adjust the ring plane / re-aim first ring to the new slit and shorten
   exposure, or move cut into the field. This is likely the fastest visible win.
2. Continue **hood/minora undercut** on the now-correct signed mound with the
   absolute overhang gate; use the sequential-traced narrower rolled tuck.
3. Revisit **perineum/anus** WIP after chart fix; massive SI 57,784 must go
   before merge. Tet contract move is required.
4. Remaining: throat-ring self-intersections (136), backfaces, unreferenced
   verts, neutral slit width, minora ridge, layer skirt, full-body/face gaps.

## Help / decisions

- Still no body-lane dependency for the next visual step: dense bed exists.
- Claude lane still separately needs full-body silhouette (0/6 ≥.99), wrapped
  face shape fail 5/6; see previous handoff.
- User decision only if needed: accept local crotch surface changes (already
  present on candidate, ~0.2% front silhouette change).
