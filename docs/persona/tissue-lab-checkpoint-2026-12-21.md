# Tissue jiggle lab — checkpoint, 2026-12-21

Saved before forking the direction: this lab has become a deep soft-tissue
experiment (likely more valuable for muscle / skin realism later); for breasts
it is **not jiggly enough yet** compared with JigglePhysics. Keep all of the
below; the next slice is a simpler JigglePhysics-style breast/chest/armpit
solver (see the next-slice plan doc).

## Entry points

- Live lab: <http://127.0.0.1:8767/#library?item=dfb4cbfc446e4440b6c5a937>
  (Project Review, launchd `dev.foreplay.project-review`).
- Lab page: `docs/persona/tissue-jiggle-lab.html`; source
  `scripts/review/tissue_lab_web/{main.js,cages.js,thigh-sites.js,squishy-field.js}`;
  bundle `scripts/review/static/tissue-lab.js`; wasm `tissue-lab.wasm`; Tina
  bundle `tissue-lab-tina.json.gz`.
- Bridge: `scripts/review/tissue_lab_wasm/src/lib.rs`; production math in
  `crates/foreplay-persona/src/secondary_motion/{tetrahedral.rs,elastic.rs,solver.rs}`.
- Proof scripts: `scripts/review/tissue_lab_web/{prove_live_lab.cjs,prove_thighs_lab.cjs,prove_material_lab.cjs,measure-squishy-field.mjs,prove_squishy_field_live.cjs}`;
  python gate `scripts/verify_tissue_jiggle_lab.py`.
- Receipts: `docs/persona/tissue-review-media/jiggle-lab-browser-proof.json`
  (66 checks), `thigh-lab-proof.json` (19), `jiggle-lab-material-proof.json` (14),
  `squishy-field-proof.json` (17), `squishy-field-live-proof.json` (12).

## What runs now

- **Block** (0.12×0.18×0.18 m): 12-tet fan / 384 / 1,296-tet grids, matched
  4-second driver, squeeze fixed (0.15→0.096 plate), block benchmark exact.
- **Tina · breasts / glutes**: four MC Tina close-up cages; whole-organ skin
  binding on the real body mesh. **Tina · thighs** is a field-only upper-thigh
  sleeve (2×487 verts, 744.2 cm², y .511–.835).
- **Motions**: Bounce, Sway, Pinch, Press, Grip (Tina); Run, Swing (Tina).
  Run = footstrike |sin|^⅔ at 2.8 steps/s with lateral alternation; Swing =
  2 s yaw windup→slash→recover; Press/Grip = arbitrary-plane collision
  (`tet_set_planes`, (+ `tet_set_spheres` not wired)); Pinch = single 20 mm
  sphere; **anchor API** `setAnchorMotion(linearAccel[3], angularAccel[3],
  centre[3])` / `clearAnchorMotion()` for any rig-driven animation.
- **Wasm additions**: tet_step, tet_step_targets, tet_impulse
  (TetrahedralTissueState::add_velocity_increment), tet_set_planes,
  tet_set_spheres, tet_create_ex (volume pressure / Maxwell equilibrium /
  relaxation), sag_frequency_hz.
- **Material**: implicit Neo-Hookean; Tina volume pressure default 400 kPa;
  Sag→frequency slider; Maxwell viscoelastic toggle (opt-in, k∞ .35, τ1.5 s);
  Tina default shear 300 / damping 6 / drive ÷3; glutes shear 260 / damping 4
  / gain 2.5; Gravity slider default .25 m/s² (9.81 → 53 rollbacks with current
  soft defaults).
- **Whole-skin**: 120 mm geodesic mask (no medial gate, 25 mm soft window),
  265 cm² per breast, 289 cm² per glute; C1 Catmull-Rom 4-control **Ragdoll
  depth field** for Bounce/Sway (checkbox, default on); boundary leak fixed with
  Dirichlet weight smoothing; corrective smoothing border not yet done.
- **Squishy field** module (`squishy-field.js`, D/J/V/F masks, thickness-scaled
  response, plastic dent, bulge, hysteresis jiggle) exists with 17/17 Node and
  12/12 live gates on a synthetic patch; not wired into TissueLab.

## Latest measured (headless Chromium, 120 Hz)

- Default Bounce: cage 31.1 mm, skin peak 13.0 mm / mean 6.38, 743/882 verts
  ≥.5 mm; upper 53/60 above cage top & 31/50 L + 31/54 R above the old 1.2992
  top move; curvature raw 42.47° → Ragdoll 23.12°; 0 rb; worst tet ~.74 over
  840 ticks; ring half-life 20 ticks, 4 rebounds, 20 % overshoot.
- Run 20 s: breast 14.0 mm peak, DFT 3.54 mm @2.8 Hz + .46 @5.6 Hz, phase lag
  13.2 ticks, L/R corr −.976; glutes 24.8 mm peak, 5.82 @2.8 + 1.91 @5.6,
  corr −.942; 0 rollbacks.
- Glutes after feel tuning: 15.7 mm cage / 7.6 mm skin, ring half-life 13
  ticks, 6 rebounds, 57 % overshoot; 0 rb.
- Swing: L/R 8.74/10.01 mm, z corr −.931, phase lag 8 ticks, worst .93, 0 rb.
- Thighs: Bounce 10.66 mm peak mean 4.73, 792/974 ≥.5 mm; Run L/R corr
  −1.000; ring half .2811 s; thickness sweep 434.9→312.7→221.1 mm.
- **Gate at checkpoint**: verify_tissue_jiggle_lab.py passes, proof_live 66/66,
  thigh 19/19, material 14/14, squishy 17/17 + 12/12, block exact.

## Known limits / why the next slice is different

- Tetra solver with rest-shape elasticity can't give the large free swinging
  "liquid bag" motion without a huge cap / pressure fight; current 45 mm
  displacement cap. Grass/gravity etc.
- Chest coverage = 120 mm mask; armpit / shoulder / lateral chest is still not
  part of the wobble. Reference: JigglePhysics breast demo = 2 deform bones
  per breast (4 points incl. virtual root/tip) + LBS weights across root→breast→tip
  and whole bra/torso; the GIF/screens show chest/clavicle armpit moving too.
- Ragdoll field is still a depth translation field from the tetra cage, not a
  true rotating/Verlet chain about the chest attachment; not "liquid volume
  momentum" yet.
- No full-body/gameplay runtime integration (anchor API exists; Swing is a
  scripted yaw pulse, not a real sword clip). No native profile field for any
  of the new lab material fields.
- See: `squishy-physics-master-plan.md`, `whole-organ-tissue-references.md`,
  `jigglemaker-volume-tracking-study.md`, `squishy-physics-phases-2-3.md`,
  `thigh-field.md`, `squishy-field.md`.

## Forked direction to preserve

The tetra/field/contact/velocity/field machinery is likely more valuable as a
**muscle system + reactive skin layer** (slap/punch dent, muscle flex,
viscoelastic/fascia, cellulite) than as a breast jiggle solver. Breast jiggle
next slice should be simplified JigglePhysics-style (Verlet chain + LBS weights
across breast, chest, armpit, liquid-bag volume). Two agent reports accompany this checkpoint:
[muscle / reactive-skin fork](tissue-lab-muscle-skin-opportunity.md) and
[next-slice JigglePhysics plan](jiggle-physics-next-slice-plan.md).
