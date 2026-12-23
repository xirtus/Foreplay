# Genny fidelity handoff — 2026-12-23

This is the current handoff after the vulva pass-13 checkpoint. It separates
**Claude's 99% body/face lane** from **Codex's vulva/pelvic anatomy lane**.

## Accepted state and branch map

- Integration branch: `origin/codex/genny-anatomy-integrated` @ **872b1333**.
- Accepted vulva geometry: pass 12 **2602736d**; pass 13 (872b1333) is docs-only.
- Body/wrap agent snapshot: `origin/codex/genny-body-shape` @ **424b2b37**.
  Its handoff is `docs/people/body-wrap-handoff.md` in that branch.
- Newer Claude branches to merge before body/face work continues:
  - `origin/claude/project-thread-o3j007` @ **474a40ff** (real calf
    muscles, hip carriage, straight Runway; includes earlier wrap-keep-head).
  - `origin/claude/wrap-hands-1798012312` @ **482e8a3c** (wrap keeps our
    own hands; groomed looks in living studio).
  - `origin/claude/wrap-keep-head-1798009161` @ **71b20794**.
- Latest fetched `origin/master` @ **b9417f60**. Integration branch was last
  merged from o3j007 at **b32ce3fa**, before the latest o3j007/wrap-hands
  tips above — merge those before further work.

No reference asset is in the repository. Reference input files live under
`/Users/xmacbookm5/Projects/persona/metahuman/`; cleaned FPMs under
`/Users/xmacbookm5/Projects/deluxeSoftware/genny-body-fitting/reference-baseline/`;
reference plates under
`/Users/xmacbookm5/Projects/deluxeSoftware/genny-anatomy-proof/reference-plates/`
(56 PNGs, not for redistribution).

## What is already accepted — vulva/pelvic

Static vulva layer (`crates/foreplay-people/src/pelvic.rs`) now has:

- A real **through-hole introitus** cut through the height field and body skin
  (underlying body triangles hidden), a rolled rim, throat lining, and fixed
  alignment to the first canal tet ring. The `h`-scale bug in the shared
  canal-radius helper was fixed in pass 4 and has a radius gate.
- Neutral aperture ≈ 10.5 × 6.6 mm after pass 6 (1.25× larger than pass 2,
  then shrunk 16%). The introitus remains visibly open, not a closed slit.
- Urethral meatus pit + lip, clitoral glans/hood, labia minora/majora relief,
  and improved tint.
- Measured reference audit: Vicky/Mandy genital group boxes 77.8×63.0‰ and
  77.9×65.3‰; clitoral envelope ≈ 6.5×13.9‰, minora per side ≈ 4.5×4.5‰,
  majora per side ≈ 19–20×32–34‰. (Nicole's urethra was measured separately.)
- Accepted dimensions: clitoral support envelope ≈ 6.8×13.66‰ (pass 11) with
  top softness; built-mesh high-relief clitoral core 5.36×21.10 mm
  (aspect 4.0); minora vertical span 5.6‰ (constant gate); majora side
  15.6‰ / inner gap 2.4‰; introitus 6.3×4.0‰.
- `Person::rebuild_pelvic()` runs after `add_rest_offsets` in
  `BodyFit::person()` so the layer regrows on the wrapped skin.
- Gates: People 25/25 at pass 12; opening gate 5/5; anatomy
  `pelvic_system` 4/4; rim/skin coupling **0.8641 < 0.95** (pass 12).
  Full band including throat/collar ≈ 0.957 is reported only, not gate.
- Tet groups and gates from earlier passes remain: canal, anal canal (internal
  only), shaft 5 segments + glans, foreskin, scrotum/testis, clitoris/hood,
  majora/minora, vestibular bulbs, anus quadrants; canonical muscle lofts.
- Houdini reference: `genny-anatomy-proof/houdini/pelvic-dynamics/REPORT.md`
  (1,248 pts / 4,608 tets; open ×3.063 aperture, band −39.8%).
- Reference anatomy audit: `docs/people/anatomy-reference-audit-2.md`.

## What is still missing / failed

1. **Hood undercut and minora undercut** are absent. Two attempts failed and
   were reverted: a ribbon over the glans gave “cat ears” (pass 9); the
   height-field taper trial did not change the “wings” (pass 13).
   The hood's two lateral raised arches are caused by the ellipse support
   itself. The accepted geometry is a height field—one z per (x,y)—so it
   cannot represent a true tucked overhang. **Next step is a separate explicit
   thin-shell surface, not another scalar tweak.**
2. **External anus / perineum / raphe** absent from the visible layer.
   All three attempts were reverted:
   - polar apron: passed geometry gates, rendered as a long pink flap;
   - cleft-wrapped polar sheet: same failed look;
   - true BFS 6-vertex body-triangle cut: thin sliver funnel.
   The tet anal canal exists and its first ring is at
   `female_anal_intro` = (0, y_pubis−0.055h, z_pubis−0.030h), radius 0.0065h.
   The body is a closed V-cleft mesh with sparse vertices there; a ring-plane
   annulus fails. Local subdivision before a surface cut is the next untried
   route, but only after the folded-shell work.
3. Remaining collar facets / bright cap above the aperture. The cap is part of
   the throat/collar lining (pass 9 tint probe); still not isolated.
4. Introitus is still a deliberate open through-hole; reference neutral is a
   closed slit. Do not confuse with pass/fail gate.
5. Minora has only a constant-based dimension gate; no independent built-mesh
   minora measurement (it merges with majora in the residual map).
6. No dedicated gate for anatomical perineal/anal surface; no undercut gate.
7. **Pose/weight coupling after wrap — measured 2026-12-23, fixed slice on
   `codex/genny-pose-coupling`** (see `docs/people/vulva-pose-coupling.md`).
   The reference skin blend put 40–83 % femur weight on the mons/labia host
   skin: at hip flexion the per-triangle host frames sheared the layer up to
   8.4x, inverted 544/38440 layer tris and moved the introitus span -8 %
   (abduction +54 %). The host verts the layer rides are now 100 % sacrum.
   The fitted wraps also move the pubic skin ~44 mm; the stale pubic
   landmark made `rebuild_pelvic()` panic ("no anterior pelvic skin under
   the vulva") for all six fitted `.fpbody`+`.fpwrap` pairs. The landmark is
   now carried by the skin the layer rides, and all six wrapped presets
   build with 0 inversions / 1.00x stretch in every hip pose. Gate:
   `foreplay-people --test pelvic_pose_coupling_gate` (2 tests, would fail
   on the old 544-inversion pose). Still open: skeleton rest/pivots and
   non-vulva weights are **not** refit after wrap; the host crease around
   the sacrum shield stretches up to 3.8x and needs a proper local weight
   solve + visual review; no GPU/tissue pose gate; no images; no wrap pair
   fits the current branch presets (the six tested are the body-shape
   branch's older base).

## Next work, in order

### Priority A — explicit folded thin-shell vulva geometry (vulva owner)
Build separate, thin, two-sided/solidified shell patches for (a) the clitoral
hood over glans and (b) labia minora under majora. Parameterize each on its own
curtain grid with a root attached to the existing skin, a free rolled edge,
and a back face; do **not** express an overhang as `z = f(x,y)`. Use existing
body anchors/grid mapping and `PelvicState` for open/spread state. Gate:
- true lateral/underside overlap with glans without interpenetration;
- one or more closed manifold shell boundaries, positive area, finite;
- envelope stays 6.5×13.9‰ (pass-11 constant gate) and current introitus
  alignment/coupling gates stay green;
- natural-scale neutral/open/3q/under renders; pass only if the silhouette
  reads like the references, not only numerically.
If the explicit shell does not look better, revert and record exactly why.

### Priority B — anus/perineum with local subdivision
Only after A. Subdivide the sparse local body triangles around the tet anal
ring before cutting a boundary loop; then extrude to the canal ring and add
radial pucker. No separate apron sheet. If it still fails visually, stop and
record; don't resurrect the previous three failed approaches.

### Priority C — polish & verification
- isolate and fix the bright cap and remaining collar facets;
- independent built-mesh minora measurement;
- natural-scale comparison against the reference plates; decide whether the
  neutral introitus should close further;
- re-render `docs/people/figures/vulva/` and update `docs/people/README.md`.

### Claude's body/face lane (separate)
Merge the newest o3j007 + wrap-hands branches first. Known state from the
paused body agent (`origin/codex/genny-body-shape` @ 424b2b37):
- Pre-face 8-pass wrap: all six mean silhouette IoU 0.9927–0.9953.
- Keep-head Vicky measured 0.98989 mean / 0.98633 min (below gate); other
  five keep-head runs not measured before stop.
- `BodyPreset::load` reads `.fpbody` + `.fpwrap`; rest reload deterministic.
- The committed gallery snapshot predates the post-face/keep-head run.
- `add_rest_offsets` only adjusts rest positions + outfit regions; it does
  **not** refit skeleton, joints or weights. Posed-body deformation after
  wrap is an open risk.
- Face-fit checkpoint: 170-number GNM face + per-reference face warp,
  99.21–99.43% landmark RMS after per-reference scaling; absolute head size
  and eye spacing still off (head size ~8 mm too long/wide; IPD 4–11 mm wide).
- Claude should own: wrap/keep-head final presets for all six, weight/skeleton
  refit after wrap, breast definition/nipple/areola detail, absolute face/eye
  size, matched-pose visual A/B, and a one-command reproducible gate.

## Quick file map
- Accepted vulva pass docs: `docs/people/vulva-shape-pass-{1..13}.md`.
- Figures: `docs/people/figures/vulva/` (`p12-*` accepted; `p13` docs only).
- Metrics: `docs/people/vulva-reference-metrics.json`;
  `docs/people/figures/vulva/p10-audit-overlay.svg`.
- Core: `crates/foreplay-people/src/pelvic.rs`,
  `crates/foreplay-anatomy/src/pelvic_system.rs`,
  `crates/foreplay-render/src/anatomy/pelvic_coupling.rs`.
- Gates: `crates/foreplay-people/tests/people.rs`,
  `crates/foreplay-anatomy/tests/pelvic_system.rs`,
  `crates/foreplay-render/tests/pelvic_opening_gate.rs`,
  `crates/foreplay-render/tests/pelvic_skin_coupling_gate.rs`.
- Reference render plates: `/Users/xmacbookm5/Projects/deluxeSoftware/genny-anatomy-proof/reference-plates/`.
- Houdini dynamic report: `/Users/xmacbookm5/Projects/deluxeSoftware/genny-anatomy-proof/houdini/pelvic-dynamics/REPORT.md`.

Do not claim the vulva is perfect yet. The accepted state is a substantial
structural/measurement improvement; the above failed attempts are honest
evidence and should not be reintroduced without a new approach.
