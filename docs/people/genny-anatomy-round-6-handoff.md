# Genny anatomy — round 6 handoff (2026-12-23)

## Branches

- **Main integration (last verified, pre-registration vulva):**
  `origin/codex/genny-anatomy-integrated` @ `90b8ae50`.
- **Registered candidate (all active gates green, visual NOT accepted):**
  `origin/codex/genny-anatomy-registered-wip` @ `20834ea8` (this branch,
  `codex/genny-vulva-next`; based `f2d2ab81` + collar pass 1).
- Unmerged attempts this round:
  - `codex/genny-vulva-undercut-2` @ `621f513c`: same-sheet y-wave hood on
    `f2d2ab81`; overhang gate passes (double-hit 36.95 mm², projected
    back-facing 37.44 mm²/373 tris), but **visual is a flat horizontal lid**
    (not accepted); SI 275→275; minora not built. Do NOT merge as-is.
  - `codex/genny-vulva-perineum-2` @ `a9ccf747`: perineum pass 2 — rest
    self-intersections 115,921→0, anus gate 4 pass and corrected arc position;
    BUT 397 rest seam crossings at front strip, 1,521 posed Walk pairs,
    legacy tet anchor unchanged; visual pucker faint. Not mergeable yet.
  - `codex/genny-vulva-perineum-bed` @ `2d092b4f`: first perineum WIP (57k SI).
  - Other refs: `codex/genny-vulva-reference-preset`, `codex/genny-vulva-bed-patch`, etc.

## Changes this round

### Spike-free introitus collar (`542a0584`)
Before: station-0 throat ring was the canal first-ring circle (x–z around a
near-+y axis), so its front half sat at z≈.0737 while the cut seam≈.0680;
it protruded ~6 mm through the 1.27mm slit as two brown "rabbit-ear" spikes
and crossed the front sheet (269 grid×detail intersections).
Now (same vertex budget + one 42-vertex ring):
1. collar ring 0 = snapped seam oval, pushed straight back `0.0038 h` (~6.3mm)
   so it stays behind the height-field sheet; it still scales with state.
2. one intermediate planar ellipse at `y=c0.y+0.0024h`, x=seam x, z=z0+0.5·ap_rx·sinθ.
3. station 1 = canal inner ring ×0.649·state_stretch, centred on the canal axis.
Measured: **SI 275→18** (269 grid×detail→0; remaining 18 detail×detail at
seam tips), deepest-ring centre off axis 0.0000mm, seam 42 verts / 10.42×1.27mm,
open seam area 3.69× neutral, topology manifold annulus [560,42], winding 0,
backfaces 126/252→165/336 (worse count but same 49% sign split).
Visual: spikes gone in neutral/under/open; introitus reads as a thin dark slit.
Other defects remain (creasing, skirt, no undercut/anus).

### Gate restated (`019b604b`)
`vulva_introitus_is_a_real_cut_aligned_to_the_canal_ring` demanded ≥8 vertices
on the old first-ring circle — the exact circle that caused the spikes. It
now verifies the new contract: 42 seam-scale interior-boundary verts lie in
the station-1 plane normal to the canal axis, on 0.649× station-1 radius, with
tet-first-ring centre still on the canal intro centre. Full people 29/29.

### Undercut pass 2 (not merged)
Same-sheet y-wave hood (`y=linear+4.0mm*sin(2πs)`, rows 34..62, lateral fade),
section graph over z (never self-crosses). Overhang gate now active and passes:
double-hit 0.03→36.95 mm², projected back-facing 0.04→37.44 mm² (373/5602 tris,
5.59% window); SI 275→275 Δ0; topology unchanged. Visual NOT accepted: flat
horizontal shelf/lid, no tapering; minora not built. Baseline SI discrepancy:
this tree reports 275 (269 grid×throat + 6 detail×detail) vs prior handoff 136.

### Perineum pass 2 (not merged)
Replaced y(x,z) bulge with Laplace/harmonic field on the dense bed (boundary 0,
plateau pins |x|<4mm) + Laplacian relax: rest SI 115,921→0, gate 4 pass,
anus_center=(0,.8544245,−.006)=corrected reference, 18.3mm above fourchette,
71mm behind; closed 5mm funnel. Remaining: 397 seam crossings with front body
strip z46-62mm, 1,521 internal pairs at Walk 0.3s (boundary pose exact 0),
legacy tet anchor old (0,.750294,.021774) needs +104.13mm/−27.77mm move,
visual pucker faint. Not merged.

### Gate audit redefinition (from prior round; already in candidate)
Overhang gate absolute world-space 0.12mm pitch: double-hit windows; target
≥8mm² (vr14 18.88/18.49/22.88), projected back-facing ≥1mm². Old 20% rule
retired (window 5602 tris vs vr14 1665). Current baseline 0.03/0.04mm².

## Verification (candidate @ 20834ea8)
- vulva_mesh_measure 13 active pass / 8 pending ignored; people 29/29; pose 2;
  skin_bed_seam 1; crotch_front 2; crotch 2; lib 17/2 ignored.
- pending honest: 18 detail×detail self-intersections at seam tips; 26
  unreferenced; 165/336 detail backfaces; global row max off-axis 4/7; neutral
  aperture 10.42mm; no minora ridge/overhang/anus; etc (gate-audit-18 context).

## Next steps
1. **Undercut refinement**: bell-tapered/phase-arched crest on same-sheet hood
   (previous flat constant-width shelf rejected), or handle free-edge minora;
   gate now achievable, but visual must genuinely read as a hood.
2. **Perineum pass 3**: exclude/interpolate front seam ring where it crosses
   the anterior bed; fix posed Walk pairs (rest clean → pose clean); decide/
   document tet anchor move. Visual pucker strength.
3. Trim the 18 seam-tip SI via local angular refinement (mid ring).
4. Continue toward accepted visual (height field still has no cavity/undercut).
5. Claude-lane: latest master now includes 5599fd7 (wrists on joints, Runway
   new body, V-shaped men etc.) that is not in candidate; merge later. Separate
   face/full-body gaps remain documented in earlier handoffs.

## Links
- Round-5 handoff: genny-anatomy-round-5-handoff.md
- Collar doc: vulva-introitus-collar-pass-1.md
- Undercut-2 doc: vulva-undercut-pass-2.md
- Perineum-2 doc: anus-perineum-bed-pass-2.md
- Latest renders: collar1-*.png, rpbed2-*.png
