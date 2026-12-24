# Squishy physics master plan

Status: 2026-12-21. This is the synthesis of six reference studies done for the
Persona jiggle lab: GN Tools 2.8.23, JigglePhysics, gcnai/jiggle-sim,
VNyan-SoftBody-Suite, MallangPhysics and (as a ruled-out control) the 2D
Tissue Simulation Toolkit. The per-reference notes are in
[the whole-organ reference study](whole-organ-tissue-references.md) and
[the three-repo study notes](#three-new-repos-notes).

## Where the lab is now

- WebAssembly tetrahedral tissue solver (production `tetrahedral.rs` + implicit
  Neo-Hookean `elastic.rs`) on the 0.12×0.18×0.18 m block and the four authored
  MC Tina close-up cages (breast 68 pts / 100 tets, glute 23 / 26).
- Tina Bounce/Sway are a localized rim-falloff weighted velocity impulse
  (`tet_impulse`, `TetrahedralTissueState::add_velocity_increment`); the body
  anchor stays still.
- Whole-organ skin binding: a 52 mm geodesic mask per region, inverse-square
  weights over the cage's free points, smoothstep edge fade, four Laplacian
  passes; the real body mesh is displaced (rest + Σw·u) and re-normalled. The
  old 104-tri cup overlay is hidden from Tina.
- Measured (headless Chromium, 120 Hz, defaults): breast Bounce skin peak
  10.0 mm / mean 2.96 mm, 235 of 244 mask verts ≥ 0.5 mm, 54.3 cm² per breast
  (was 26.5); glute Bounce 4.8 mm / mean 2.23 mm, 78/78 verts, 42.9 cm² per
  glute (was 22.2); breast Sway 22.4 mm, glute Sway 6.3 mm; Pinch now moves
  whole skin too (5.2 mm peak, 149/244 ≥ 0.5 mm) though its contact is still
  one 20 mm sphere. 0 rollbacks, anchor [0,0,0]. 48/48 browser checks after the merged whole-organ pass (below).
- Phases 2–3 lab status: a Tina-only whole-cage volume-pressure term (default
  400 kPa; block stays exactly at the old material) and opt-in Maxwell
  viscoelasticity (k∞ .35, τ 1.5 s) now exist in `elastic.rs`, plus a
  `sag_frequency_hz` helper and lab Sag control. See
  [the Phase 2–3 report](squishy-physics-phases-2-3.md).
- Gaps: the pinch/grip is a point contact; the cage is still an open front cup
  (33/17 pins), not a closed organ; the binding is a lab surface-deform, not
  authored skin weights; no heterogeneous "squishy field" for stomach /
  cellulite / marshmallow.

## Merged whole-organ pass (live lab, 2026-12-21)

The isolated Phase 1 / 2–3 / 4 branches and the upper-pole mask fix are merged in
the live lab and verified together:

- **Whole-organ mask** — WHOLE_SKIN geodesic radius 85 mm plus a 13 mm medial
  cleft gate (16 mm smoothstep): breast 244 verts / 132.1 cm² per side (was
  122 / 54.3), rest-y 1.1710..1.2992; glute 118 / 141.1 cm², rest-y
  0.8179..0.9529. 60/60 breast verts above the cage top move ≥0.5 mm at the
  bounce peak (upper mean 2.23/2.13 mm vs lower 3.50/3.35 mm L/R; 31/31 above
  the old mask top); 38/41 + 37/40 glute upper verts move. Default Bounce:
  breast skin 10.2 mm peak / mean 2.86, 456/488 verts; glute 5.5 / 1.53,
  201/236. 0 rollbacks.
- **Press and Grip** (whole-organ contact, `tet_set_planes` local-frame
  half-spaces; Tina-only buttons, Contact depth 2–24 mm default 12, Rate
  raised-cosine): breast Press 12.0 mm compression, 35/35 free verts,
  silhouette +8.0 % (other axis −19.9 %), skin 10.6 mm; breast Grip 12.0 mm,
  35/35, +5.7 % silhouette, skin 5.1 mm; glute Press 12.0 mm, +38.0 %
  silhouette at the merged pressure, skin 17.3 mm; glute Grip +11.5 %, skin
  3.0 mm. All 0 rollbacks. `tet_set_spheres` also added (two 35 mm pads wasm
  test) but not wired to UI.
- **Volume pressure** (Tina only, default 400 kPa; block always 0): drift
  halved (pinch breast 1.56→0.44 %, glute 7.22→1.87 %; hold-release peak
  ≤1.84 %, 0 % at 2 s), bounce peak rises to ~20–22 mm at 400 kPa (worst tet
  0.509, 0 rb). Caveat from merge: glute Press at 400 kPa reaches worst tet
  0.085 (still 0 rb) — tune pressure lower before promoting.
- **Material controls** (Tina only): Sag 0–300 mm → `sag_frequency_hz` (110 mm
  =1.50 Hz, 25 mm =3.15 Hz measured), Maxwell viscoelastic opt-in (k∞ .35,
  τ1.5 s, 6 s step → 0.3619; default off), volume-pressure slider. Block
  benchmark numbers exactly unchanged.
- **Squishy field** — additive module + standalone synthetic-patch page merged
  (`squishy-field.js`, `squishy-field-lab.html`), 17/17 Node gates and 12/12
  live gates; still not wired into TissueLab and no Tina stomach mask yet.
- **Proofs after merge**: `prove_live_lab.cjs` 48/48 (includes whole-skin,
  upper pole, Press/Grip), `prove_material_lab.cjs` 14/14, `prove_squishy_field_live.cjs`
  12/12, verify_wasm exact block numbers, `verify_tissue_jiggle_lab.py` all
  pass, unittest OK.

Still open: closed cage + no-leak volume proof, organ-scale contact for glute
at high pressure stability, wiring squishy field into Tina/stomach/cellulite, anisotropic
material, and authored profile promotion.

New primary source: [Lewdineer volume-tracking / JiggleMaker study](jigglemaker-volume-tracking-study.md) — the supplied .blend's Phys_deform mask is 0.057 m² = 26.6 % of the main mesh (≈285 cm² per breast, comparable to our 265 cm² 120 mm mask), with cloth mass 4 kg, gravity 9.81, pressure factor 10000, tension 1.86, shear damping 50, shrink .14; the JiggleMaker video adds painted gradient influence maps per part (Chest_Jiggle_Jiggle_Influence_L/R, Leg_Jiggle, Arm_Jiggle, Butt ...). Soft influence painting + corrective-smooth border + layered per-part softness is the next emulation step.

## Reference map — what to take, what to leave

| Source | Model | Take | Leave |
| --- | --- | --- | --- |
| **GN Tools 2.8.23** (Blender, cage physics) | closed low-poly cage solved, full skin Surface-Deform, XPBD, internal pressure | closed cage per region; pin weight 1−w / attachment-band pin falloff; Surface Deform = cage is solver + full skin is display; internal pressure p·(V0/V−1)·n or a V−V0 constraint; breast preset pressure .86, HIGH cage | Blender-only graph, fake pre-stress p·V0/V·120 form |
| **JigglePhysics** (Unity) | Verlet transform-chain (bones), stiffness/soften/angleLimit/stretch/drag, colliders | "soften near rest" easing; stretch / angle limit guards; a few jiggle points + smooth skin weights is enough for a whole-breast look; breast preset .75/.85/.65/.55/.033 | Unity Jobs, bone-chain approximation as the volumetric truth |
| **gcnai/jiggle-sim** | 6-DOF lumped breast (3 depths, mass .35/.40/.25), generalized Maxwell two-branch spring, anisotropic tension-only ligaments, ray-spring wall; warp depth field + post-hoc volume | generalized Maxwell viscoelasticity (k∞ .35, τ2 1.5 s) for the tet material; anisotropic link stiffness; tension-only tethers; sag→frequency calibration; frequency scaling f/√size; golden-trace tests | 6 lumped masses as solver; global cross-section rescale for volume; cosmetic upper ripple beyond volume; fixed breast ellipsoids |
| **VNyan SoftBody Suite** | post-skinning C# deformer: Wobble springs, PBD "Jell-o" surface cage, Squish, stateless Field stack | geodesic weights, normal-gated barycentric skin transfer, mesh-cage binding; field stack as optional overlay (contact dent, volume pass, inflate, ripple, motion-jerk exciter, organic squash); softness mask = mask·(1−stiffness); anti-clip-last ordering | surface-only solver as the volumetric truth; remesher; garment/bone/UI; presets as physical constants |
| **MallangPhysics** (UE, MIT) | GPU 2D contact-map UV atlas (no particles): screened-Laplacian dent, Fung compression law, bulge transfer, friction/drag, plastic depth; jiggle = per-inertia-group 6-DOF damped oscillator | sag-calibrated ω=√(g/sag) closed-form oscillator; Fung compression stiffening; thickness-scaled response radius; volume-preservation scalar v; plastic accepted-dent + exponential recovery (memory foam); two-layer skin bend/Flex islands (cellulite); skin masks Depth/Jiggle/Volume/Flex | whole GPU atlas/carrier/Nanite/SDF stack (we have true geometry); Win64-only UE; unpublished table generator |
| **Tissue Simulation Toolkit** | 2D Cellular Potts Model (research, GPL2+) | — (concept of fibrous ECM only) | not applicable: 2D, stochastic, no closed-surface volume |

## The quality ladder (what "perfect" means)

1. **Whole organ moves.** Every visible skin vertex of the organ carries the
   cage's displacement field; silhouette changes, not an overlay patch.
2. **Volume response.** Squash produces lateral bulge and a reaction force;
   global volume is preserved within a small budget; no net squeezing.
3. **Contact works everywhere.** Plate press, two-sided grip, finger poke,
   squeeze; broad contact needed for whole-boob; contact uses the same field.
4. **Material identity.** Nonlinear stiffening, viscoelastic creep and recovery,
   anisotropy, hard/soft layers, thickness-dependent response.
5. **Heterogeneity.** Per-vertex/per-region masks: stomach softness, cellulite
   tether spots, leg jiggle tied to gait; marshmallow-scale softness.
6. **Stable, fast, repeatable.** 120 Hz deterministic, zero rollbacks on the
   defaults, fixed budgets, golden traces.

## Phased plan (ranked by effort/payoff)

### Phase 0 — keep the proof harness honest (done)
34/34 browser checks (`scripts/review/tissue_lab_web/prove_live_lab.cjs`,
`docs/persona/tissue-review-media/jiggle-lab-browser-proof.json`), wasm
benchmark check, verify script. Every later change must keep them green and
extend rather than weaken them. Measure **actual |pos−rest|** and coverage, not
just solver "lag".

### Phase 1 — whole-organ contact (P0, no solver change)
Generalise the block plate into a local-frame half-space (point + normal) and
enable it on Tina; add an opposed pad or two large capsules closing on the
organ: a **Grip** motion for whole-boob / whole-butt. Contact footprint covers
the 48×75 mm breast / 64×65 mm glute projection; compress ~12 mm. Acceptance:
silhouette width ⟂ press axis grows ≥5 %, depth compresses 12±2 mm, ≥90 % of
free cage verts move ≥0.5 mm at 12 mm grip, 0 rollbacks. This is the immediate
"whole boob, not a point" fix.

### Phase 2 — volume and pressure (P1)
Add a global cage volume term to the default implicit path: `p·(V0/V−1)·n` or
an XPBD-style `C = V − V0` constraint; rest volume is the authored cage volume.
Close the open cage rim at the chest wall / pelvis (keep that rim pinned) then
add pressure. Acceptance: |ΔV|/V0 ≤2 % at peak and ≤0.5 % 2 s after release;
F(V0)=0, outward at 0.8 V0, inward at 1.2 V0; closed cage has no free boundary
leak; zero rollbacks for 10 s.

### Phase 3 — material feel (P1–P2)
- Sag-calibrated damped oscillator for Bounce/Sway (from MallangPhysics):
  f = √(g/sag)/2π clamped 0.1–30 Hz, closed-form exponential step, ζ = .25,
  no residual at rest, frame-rate independent.
- Viscoelasticity: one or two generalized-Maxwell branches (jiggle-sim's
  k∞=.35, τ2=1.5 s) in `elastic.rs` (history states per tet).
- Anisotropic / tension-only tethers and directional wall stiffness; soften
  near rest (JigglePhysics); Fung compression stiffening (Mallang).
- Acceptance: step-hold 6 s → normalized force 0.35±.05; free-bounce frequency
  within 10 % of baseline; no rollback; all values finite.

### Phase 4 — the "squishy field" layer (stomach, cellulite, legs)
Build a *separate* additive field on top of the tet solution, not a second live
deformation: per-vertex authored masks for Depth / Jiggle / Volume / Flex;
thickness-based response radius (from skin to core/bone); contact dent with
screened-Laplacian / response falloff; volume transfer (bulge) with scalar v
(0 = foam compressible, 1 = incompressible bulge); plastic accepted depth with
exponential recovery (memory foam); two-layer skin bending for cellulite;
motion-jerk excitation with hysteresis; optional ripple for surface detail.
Acceptance: monotone dent vs press depth, bulge volume ≈ dent volume at v=1,
zero bulge at v=0, residual dent decays at RecoveryRate and zero at
MemoryTime 0; a 0.08 m/s front-node impulse gives p95 displacement ≥25 % of
apex in the 2–4 cm band; ≥90 % of mask skin triangles receive weight; seam
weight ≤.02.

**Prototype status (2026-12-21):** design spec, new additive module and a
measured standalone prototype are in [squishy-field.md](squishy-field.md) and
`scripts/review/tissue_lab_web/squishy-field.js`. The Node harness is
17/17 gates and the live synthetic-patch page is 12/12 gates; it is not yet
wired into TissueLab's `main.js` and no Tina stomach mask or native profile
field exists yet.

**Thighs (2026-12-21):** the field-only `Tina · thighs` lab option lands the
first live field use outside a cage (two upper-thigh sleeves, 974 verts /
1,488 cm², Bounce + Run, 10.66 mm peak, 0 tets, 0 rollbacks; 19/19 new live
checks, existing 66/66 pass). See [thigh-field.md](thigh-field.md).

### Phase 5 — heterogeneity and performance
Per-region material fields (shear/bulk, ζ, creep τ, shear anisotropy); soft
stomach (low shear, long creep), cellulite as local inward tethers/low-stiff
lobules over a taut bending sheet, marshmallow-scale large compression needs
nonlinear bulk + friction/contact. Budget: keep 120 Hz, no per-frame
allocations; mask only the affected verts; measure ms vs the current baseline
(Tina solve p95 .2–.3 ms; block 1,296-tet .9–1.5 ms).

## Three-new-repos notes (short)

- **gcnai/jiggle-sim** — a 6-DOF *lumped* breast, not a mesh solver: 3 depths
  per breast (mass .35/.40/.25), generalized Maxwell, tension-only ligaments
  (toe → linear → tail) and anisotropic axial/shear links, directional
  rib-wall spring; explicit Euler h=1/2000 s. Rendering is a kinematic depth
  field (3 Newton steps) + a post-hoc volume rescale. Useful for constitutive
  vocabulary, frequency scaling f/√size, mask/authoring, golden-trace tests.
- **VNyan-SoftBody-Suite** — a post-skinning C# field deformer: Wobble (modal
  springs), Jell-o (PBD surface cage), Squish, Field (contact, inflate, ripple,
  motion exciter, organic squash, fat-noise). No volume constitutive law.
  Useful for geodesic weights / barycentric transfer and as an authoring
  blueprint for an optional field overlay.
- **MallangPhysics** — UE/MIT GPU contact-map atlas: screened-Laplacian dent,
  Fung compression, bulge, drag, plastic depth; jiggle is a separate 6-DOF
  damped oscillator per inertia group with sag-calibrated frequency;
  per-vertex Depth/Jiggle/Volume/Flex paint; thickness-based response; two-layer
  skin flex. Useful for material feel and squishy-field ideas; skip the GPU
  atlas stack (we have real geometry).

The references all agree on the direction: our tetra solver should stay the
volumetric truth; add a closed cage + global pressure, a whole-organ grip,
sag/viscoelastic material, then an authored heterogeneous field for the
softer/jigglier surfaces.


## Implementation status — Phases 2–3 (lab, 2026-12-21)

Added in the isolated Phase 2–3 copy and measured in the browser/WebAssembly lab:

- **Volume pressure** — `TetrahedralElasticMaterial::volume_pressure_pa` adds
  `p·V0·(V/V0 − 1 − ln(V/V0))` to the implicit Neo-Hookean `evaluate`; gradient
  `p·(1 − V0/V)·Σ∂V/∂x`, zero at rest, momentum-conserving, convex in V.
  Tina-only lab slider (0–400 kPa, default 400 kPa); Block always passes 0 and
  `verify_wasm.mjs`'s numbers are exactly unchanged. 6×6×6 block squeeze drift
  p95 0.647 % → 0.132 %; Tina pinch drift (breast) 1.56 → 0.44 %, (glute)
  7.22 → 1.87 %; hold-release peak drift ≤ 1.84 % on all four regions, 0 %
  2 s after release; 0 rollbacks. Cage is still the open pinned-rim cup.
- **Maxwell viscoelasticity** — opt-in Tina checkbox: per-tet `F_v` history,
  shear branch k∞ .35 / τ 1.5 s, full elastic bulk, exact exponential update
  per substep, reset on seed. 6 s held 2 % shear step → normalized force
  0.3619 (analytic 0.3619, acceptance 0.35 ± .05); 60 vs 120 Hz agree; 0
  rollbacks in 30 s. Full-drive 1.5 Hz resonance pushes the displacement
  toward the 45 mm cap after ~60 s — keep off / lower the motion level.
- **Sag calibration** — `sag_frequency_hz(sag_m) = √(g/sag)/2π` clamped
  0.1–30 Hz + `SAG_DAMPING_RATIO = .25`; lab Sag slider sets the Tina
  Bounce/Sway frequency (110 mm → 1.4996 Hz measured cadence, 25 mm →
  3.148 Hz).

Checks: 16/16 Rust tests, all `verify_wasm.mjs` checks with exact block
numbers, 34/34 `prove_live_lab.cjs`, 14/14 `prove_material_lab.cjs`. Receipts
under `docs/persona/tissue-review-media/`; details in the report above.
