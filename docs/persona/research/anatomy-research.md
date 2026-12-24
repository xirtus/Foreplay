# Body anatomy / body-type parity — research, gates, and next brief

**Owner:** `anatomy-research` (delegated research note, 2026-12-20 CST)
**Scope:** Super Persona body type coverage and anatomical surface detail.
**This pass made no source-code changes.** New files are this report and its
machine-readable register
[`anatomy-research-register.json`](anatomy-research-register.json).
All numeric claims come from the linked local evidence, from the two read-only
probes recorded in §1.6, or from the linked external source. External items
were accessed 2026-12-20.

**Executed follow-up (2026-12-20):** [mhr-identity-parity-probe.md](mhr-identity-parity-probe.md)
records the §7 first-step result: the vertex map is bijective, the 20 body
identity morphs match official LOD1 `shape_vectors[0..19]` (max 1.144e-7 m),
and the bounded reach fit passes **5 of 6** City Crowds tiers at ≤ 2 cm. The
one miss (Female/UnderWeight shoulder span, +3.675 cm) is
`scale_shoulder_width` at its release lower limit −0.2; allowing −0.384 gives a
full fit. Receipt: [mhr-identity-parity-probe.json](mhr-identity-parity-probe.json);
script: `scripts/probe_persona_mhr_identity_v122.py`; pinned by
`crates/foreplay-persona/tests/mhr_identity_parity_probe.rs`.

**Executed follow-up (A2, 2026-12-20):** [humanoit-macro-mapping.md](humanoit-macro-mapping.md)
implements Humanoit's 29-control macro layer as a separate Rust state
(`humanoit_macro.rs`, schema `foreplay.persona.humanoit-body-macro/1`), with a
69-case parity fixture generated from the pinned upstream JavaScript. The
geometry probe finds **20 of 29** controls active through the ported
`parameters.js` identity/skeleton mapping; 9 are handled by Humanoit layers
that are not ported (`shape.js` sculpt, `headScale`, height rescale) and are
flagged inactive in the spec. The opt-in shoulder-width extension is
`mhr_skeleton_limits::MhrSkeletonLimitPolicy::ReleaseV122WithShoulderReachExtension`
(release default unchanged; −0.39 lower bound only). Not wired into
`CharacterDocument`/commands/UI; no 29/29 claim.

**Executed follow-up (native evaluator, 2026-12-20):** [mhr-static-evaluator.md](mhr-static-evaluator.md)
adds the native Rust MHR v1.2.2 rest evaluator
(`crates/foreplay-persona/src/mhr_static.rs`): identity45 + model-parameters-204
→ FK → LBS over the official LOD1 arrays (loaded from local NPZ files only).
On all 69 Humanoit macro cases it matches the official torch-derived reference
to **9.537e-7 m worst over 69×18,439 vertices** (gate 0.5 mm); release median
**0.732 ms** (gate 5 ms). Static rest only; no pose correctives, no
CharacterDocument wiring, no asset ship.

**Executed follow-up (persistence, 2026-12-21):** [humanoit-macro-persistence.md](humanoit-macro-persistence.md)
adds an optional validated `humanoit_macro` field to `CharacterDocument` and
`SuperPersonaProject`, revisioned `publish_humanoit_macro` /
`with_revised_humanoit_macro` / getter, program commands (set/reset/clear/
publish) and a read-only `evaluate_humanoit_macro(&MhrStaticModel)` bridge.
The existing 128-control `body_controls` state is untouched and separate.
The persisted state stores control values only; the caller supplies the MHR
NPZ assets and applies `MhrSkeletonLimitPolicy` (default release ±0.2; opt-in
shoulder extension lower −0.39). No Player/Studio wiring.

**Executed follow-up (ANSUR II external baseline, 2026-12-21):**
[ansur-ii-validation.md](ansur-ii-validation.md) adds a hash-checked public
ANSUR II probe (4,082 male + 1,986 female; deterministic 80/20 held-out split;
aggregates only, no rows shipped). **Both six-preset families are not
ANSUR-calibrated.** `PersonaBodyPreset` chest/waist/hip held-out median
absolute error is 6.3–16.3 / 7.95–24.85 / 5.8–14.25 cm; its closest-definition
arm length is 1.25–2.6 cm but athletic/curvy/broad shoulders sit at the
99–100th biacromial percentile. City Crowds: median 5.4–15.5 cm chest /
7.9–29.4 cm waist / 4.9–31.8 cm hip, no better than a sex+height OLS line, and
uneven percentiles (female_normal waist 17.7th, male_normal chest 78.9th,
male_over hip 100th). City Crowds girth definitions all differ (outfit
convex-hull slices vs skin tape; waist ANSUR omphalion; shoulder joint span
has no ANSUR equivalent; upper arm joint centers vs acromion-radiale).
**A3 gap remains:** the raw preset comparison fails the ≤3 %/≤6 % gate, and an
ANSUR-landmark-matched operator plus the 8-measure held-out identity+skeleton
fit are still pending. Macro 69-fixture reach envelope covers 98.9 % male /
94.1 % female held-out core-4 (range only, not a distribution); female stature
P5 is 0.48 cm below envelope min.

**Executed follow-up (ANSUR landmark-matched surface operator, 2026-12-21):**
[ansur-ii-landmark-operator.md](ansur-ii-landmark-operator.md) implements the
bounded A3 operator on MHR skin: horizontal plane at the subject's own ANSUR
`chestheight` / `waistheightomphalion` / `buttockheight` from mesh floor, true
triangle-plane intersection loop (no hull), torso loop = largest perimeter
(3,165 slices; loop count median 3). On the six MHR bodies fitted to the City
Crowds ladder, the old → ANSUR-matched median error (6 presets × chest/waist/
hip) improves in only **11 of 18** cells; mean of cell medians **12.78 →
13.64 cm** (P90 22.55 → 24.29 cm; chest worse, waist flat, hip better).
Same-loop hull vs surface difference is only median **0.16 cm** / P90 1.01 cm.
So slice height + hull were real confounds, but NOT the whole gap: real
cross-sectional/volume mismatch remains in the six fitted MHR presets
(width errors 2.07–14.25 cm, depth 1.65–16.57 cm; area proxy 65–792 cm²).
Untouched: exact surface-landmark point, posture/respiration/tape compression,
shoulders/limb lengths. No runtime changes; raw ANSUR rows stay temp-only.
**A3 still not passed**; per-subject ANSUR-latent fit remains next.

**Executed follow-up (per-subject fit pilot, 2026-12-21):**
[ansur-ii-subject-fit-pilot.md](ansur-ii-subject-fit-pilot.md) fits
identity20 + 11 skeleton body scales per subject (31 bounded variables,
scipy least_squares, prior 0.05) to ANSUR **stature + chest + waist + hip**
on a 20-subject (10M/10F) stature-stratified held-out pilot. All 20 converged
(max training residual 0.008 cm). Held-out 6 width/depth fields improve
**all six**: mean median 4.65 → 2.49 cm, mean P90 12.49 → 4.12 cm. A second
leave-one-girth-out pilot (same 20; one of chest/waist/hip withheld per
subject) improves median 12.75 → 3.99 cm, P90 26.06 → 15.0 cm (15/20 subjects
improved) but 5 worsen. **A3 still not passed** (only waist breadth median
≤3 % after; no width/depth P90 ≤6 %). Still unresolved: exact surface landmark
points, posture/respiration/tape compression, shoulder/limb lengths and the
other 8 A3 held-out girths/lengths; n=20, no cross-subject model, heavily
under-determined 31 vars for 4 targets. No runtime changes; raw rows temp-only.

**Executed follow-up (expanded cohort + new heldout measures, 2026-12-21):**
[ansur-ii-subject-fit-extended.md](ansur-ii-subject-fit-extended.md) is a
**disjoint n=40** cohort (20M/20F; 150.1–189.7 cm) with the same 31-variable
solver. 40/40 converged (max train 0.017 cm). The round-18 width/depth result
**replicates in aggregate**: mean median 4.96→2.45 cm, mean P90 11.68→4.30
cm; but only **5/6** medians improve (chest breadth worsens 6.35→7.43 while
its P90 improves 26.7→9.6); 6/6 P90 improve. New held-out circumferences:
thigh 4.75→2.41 median (28/40), calf 2.05→2.01 (23/40), wrist 1.88→1.82
(32/40); mean med 2.89→2.08, but no circumference meets the ≤3 %/≤6 % gate.
Arm joint lengths unchanged (definition-adjacent); shoulder joint span
4.08→3.35 (28/40) is descriptive only, not biacromial/bideltoid. Dataset gaps:
biceps/forearm are flexed-pose; no knee/elbow circumference; no infrathyroid
height anchor for neck; no MHR shoulder surface landmarks. A3 still open.
No runtime changes; no raw rows.

**Executed follow-up (learned measurement→latent map, 2026-12-21):**
[ansur-ii-learned-prior.md](ansur-ii-learned-prior.md) fits a new 40-subject
**training-split** cohort (20M/20F; 150.6–189.7 cm; 40/40 converged, max train
0.015 cm) with the same 31-var solver, then learns a 6-input ridge map
(sex + standardized stature/chest/waist/hip) to the 31 latents; λ=0.1 chosen by
5-fold training CV (2.389 cm width/depth mean median). Direct prediction on the
round-19 n=40 heldout cohort: width/depth mean median **4.961→2.509 cm**
(per-subject 2.451), mean P90 **11.681→5.124** (per-subject 4.301); new circum
mean median 1.904 (per-subject 2.083); stature P90 1.504 cm (fails ≤1 cm).
Same model on the independent round-18 n=20 cohort: 2.456 vs 2.491 per-subject
(neutral 4.652), P90 4.811 vs 4.123. So a simple learned map reproduces the
median-level per-subject gain without optimization; **A3 still fails** (no
width/depth median ≤3 % or P90 ≤6 %, P90 worse than per-subject, 8-name gaps
unchanged). Training latents live only in `/tmp`; aggregate receipts only.

**Executed follow-up (learned-prior refit + 8-name feasibility, 2026-12-21):**
[ansur-ii-learned-prior-refit.md](ansur-ii-learned-prior-refit.md) refits the
31 latents around the round-20 conditional ridge mean with the empirical
training residual scale (weight 0.01; 4 ridge-start stalls recovered by a
baseline-fit fallback). 40/40 converge; n=40 width/depth mean median
**2.482 cm / P90 4.270** (per-subject baseline 2.451 / 4.301; direct ridge
2.509 / 5.124); new-circ 2.076 / 4.387; stature P90 **0.001 cm** (direct 1.504).
So the refit fixes stature and the direct-map tail but only matches, not
beats, the baseline. A3 still fails: only waist breadth median ≤3 %, no field
P90 ≤6 %. Extra shoulder/arm ridge inputs improved CV but not heldout and
were not adopted. [ansur-ii-eight-measure-feasibility.md](ansur-ii-eight-measure-feasibility.md):
only thigh/calf/wrist have proxy operators and all fail; neck lacks a height
anchor, biceps/forearm need a flexed pose, knee/elbow have no ANSUR
circumference column, shoulder lacks MHR surface landmarks. **With current
data the 8-name A3 gate cannot be passed.** No runtime changes; aggregate only.

---

## 0. Bottom line

The 128-control body system is a *broad, deterministic, analytic delta layer*.
It is not yet a validated body-type model, and the licensed MHR starter is only
part of the official MHR model. The single largest unused asset is the rest of
the **Apache-2.0 MHR v1.2.2 parameterization**: 20 body identity PCA shapes
(already in the starter, unlabelled), **68 named skeleton transform
parameters**, the 204-parameter pose transform, sparse pose correctives, and
the other LODs. The current starter literally carries `pose_correctives: false`
in its receipt.

**Top three, in order**

| Rank | Approach | Why now | Cost (engineer-weeks) | Go/no-go (short) |
| ---: | --- | --- | ---: | --- |
| 1 | **A1 — MHR v1.2.2 native static identity + 68 skeleton transforms** | Apache-2.0, already partly owned; replaces hand-tuned growth curves with real statistical shape and real bone-length controls; unlocks body-type reach | 2–3 | ≤ 0.5 mm max vertex error vs official MHR LOD1 on 32 sampled identity/skeleton vectors; ≤ 5 ms/eval; 0 NaN |
| 2 | **A2 — Humanoit 29-control macro mapping over MHR** | MIT mapping already names the 29 MHR body controls and shows exact indices; cheapest semantic body-type layer; no new geometry | 1–2 | Rust mapping ≡ upstream JS (≤ 1e-6); 29/29 controls move the expected measure; MHR vertex parity ≤ 0.5 mm on 10 presets |
| 3 | **A4+A3 — plane-cut measurement operator + ANSUR II held-out calibration** | turns "reproduced by construction" into an independent test; tells us which controls are actually valid | 3–5 | 40 ANSUR II subjects: held-out 8 girth/length median error ≤ 3 %, P90 ≤ 6 %, stature error ≤ 1 cm |

**First step (about one day, read-only):** verify that the 20
`Body - MHR body 01..20` morph targets in our starter are the release's
`shape_vectors[0..19]` identity shapes and profile the 68 skeleton parameters'
reachable range against the six City Crowds targets. This pass already did the
cheap half: `shape_vectors[0..19]` magnitudes match the starter morphs exactly
after a 100× unit factor (e.g. 3277.50 mm vs 32.78 mm), and `rig.npz` names all
321 parameters. The remaining half is the same probe run through the official
MHR evaluator. Details in §7.

**Do not start with** a bespoke anatomical detail sculpt, tetrahedral FEM, or a
new synthetic statistical model. They are either licence-blocked, cost-prohibitive
at this point, or answer the question before we can independently measure the
base body. The original optional detail layer stays in the plan as wave 3.

---

## 1. What the local evidence actually establishes

### 1.1 Body controls — broad, deterministic, not yet a validated body-type range

From [body-controls.md](../body-controls.md), [body-controls-city-crowds.md](../body-controls-city-crowds.md)
and [super-persona-status.md](../super-persona-status.md):

- **128 controls in 10 groups**: Proportions 16, Age 2, Build 9, Breast 18,
  Glute 30, Hip 8, Calf 4, Hand 14, Foot 14, Measurements 13. All 127 geometric
  controls move the canonical MHR probe at the tested extreme; 0 silent no-ops;
  minimum moved-vertex count 142; minimum max-delta 3.339 mm; maximum
  max-delta 273.227 mm. Neutral state moved 0.
- **27-value absolute measurement table** with an absolute↔offset converter
  (`BodyMeasurementValues`, `to_measurements`, `from_measurements`). `Rise` and
  `Shoulder Height` are read-only; 13 new `measurements.*` offsets were
  appended after the original 115 ids. Names, order and bounds were preserved.
- **The fields are analytic, not calibrated.** `evaluate_body_controls` applies
  measurement-solver scaling plus landmark-derived analytic fields (breast and
  glute ellipsoids, hip/trochanter bands, calf bands, hand/foot boxes...). The
  gap table itself says the 13 measurement fields are "not calibrated against
  UE body responses" and the three latent axes were not calibrated: see
  [body-controls.md](../body-controls.md) §7.
- **Age honesty gap.** Between 18 and 45 the inherited growth curves are a
  plateau; `age.years` changes dermal values only. Ages 8 and 70 change
  stature/leg geometry, but there is no age soft-tissue field. Same doc, §4
  and §7.
- **Six City Crowds presets are a construction, not a validation.** They set
  the five mapped measurements to reference targets, so the reported
  "max abs error 0.0000 cm" and "ratio error 0.0000" prove the mapping math,
  not the resulting body. The source "body" meshes turned out to be 97.4 %
  hand-dominant hand patches; the ladder is a jeans+turtleneck+loafers
  convex-hull surrogate. `male_over` already sits at waist +29.83 of ±30 and
  hip +24.49 of ±25 (no headroom for heavier tiers). No arm-muscle reference,
  no calf/thigh silhouette targets, no age or muscle tiers.
- **No anatomical surface-detail layer and no soft-body.** [body-controls.md](../body-controls.md) §7
  records explicit nipple/areola/gland and genital detail as missing; a
  separate [secondary-motion.md](../secondary-motion.md) profile is opt-in
  jiggle applied after static shape, not static anatomy.
- **"128 controls evaluate" is not "all body types".** [super-persona-status.md](../super-persona-status.md)
  still lists body/anatomy/hair coverage as a top open gate.

### 1.2 The MHR starter leaves much of official MHR on the table

From [mhr-native-starter.md](../mhr-native-starter.md), the local starter
receipt and [humanoit-anatomy-review.md](../humanoit-anatomy-review.md):

| Property | Local starter (`MHR Full Body Starter.glb`) | Official MHR v1.2.2 |
| --- | --- | --- |
| Source | LOD 1 FBX cooked from `assets.zip` (sha256 `e4f4f205…d6b94`) | `assets.zip` + per-LOD `mhr-assets-v1-lodN.zip` + common `rig.npz` |
| Vertices / triangles | 19,455 GLB vertices (18,439 welded), 36,874 triangles | LOD 1: `base_shape` 18,439 × 3; faces 36,874 × 3 |
| Geometry status | one closed component, 0 boundary, 0 non-manifold | — |
| Armature / skin | 126-joint FBX armature; 1–4 influences | 127 joints incl. `body_world`; 4 influences LOD1–4, 8 at LOD0 |
| Surface directions | **117** named `Body - MHR body 01..20`, `Face - MHR head 01..20`, 5 hand, 72 expression | `shape_vectors.npy` = (117, 18,439, 3) |
| Skeleton transforms | **not included** | 68 parameters (6 `*_length_flexible` + `scale_*`) |
| Pose transform | FBX armature FK only, 1 clip `Forearm flex` | 204 model parameters (136 pose + 68 skeleton) |
| Pose correctives | **`pose_correctives: false`** in receipt | `corrective_blendshapes.npy` = (3000, 18,439, 3) at LOD1 plus sparse MLP activations |
| LODs | LOD1 only | LOD0–6: 73,639 / 18,439 / 10,661 / 4,899 / 2,461 / 971 / 595 vertices (paper) |
| License | Apache-2.0 with `LICENSE-MHR.txt` | Apache-2.0 |

The paper [MHR: Momentum Human Rig](https://arxiv.org/html/2511.15586v3) describes
the formula and the decoupling: identity shape is 45 coefficients (20 body + 20
head + 5 hand), identity does **not** change limb lengths/height, and the
skeleton is explicitly controlled separately by 68 transformation parameters.
The body identity space comes from ~7,110 filtered scans. This is the
anatomy-inspired, artist-friendly decoupling that matters for parity. In practice
our current 128 analytic fields fold height and length into measurement-scaled
positions; MHR gives a cleaner split.

### 1.3 The starter's body identity morphs — probe (this pass)

Read-only parse of `MHR Full Body Starter.glb` target accessors:

- 20 body identity targets are `sparse` glTF accessors with 9,321–9,327
  non-zero vertices each (out of 19,455 GLB vertices).
- Per-unit max vertex displacement falls from **32.78 mm** (body 01) through
  12.58, 9.97, 4.17, 4.11, 4.63, 2.89, 3.62, 2.23, 1.87, 1.60, 3.86, 1.47,
  3.02, 1.70, 2.31, 1.13, 1.52, 1.32 to **0.95 mm** (body 20). At the official
  ±3σ typical range those become roughly ±98 mm … ±2.9 mm, so none is
  degenerate. They are an unused (because unlabelled) statistical shape basis
  sitting in the shipped starter.

### 1.4 Humanoit's 29 MHR body controls are a usable semantic layer

From Humanoit at pinned revision
`29ef3b4d429ff6211194d36fe369158e784d0e1c`:

- [`src/body/parameters.js`](https://github.com/azakhary/humanoit/blob/29ef3b4d429ff6211194d36fe369158e784d0e1c/src/body/parameters.js)
  defines 29 controls in five groups: Body (height, frame, fullness, muscle),
  Torso (shoulders, chest, bust, waist, hips, seat, depth, torsoLength), Legs
  (legLength, thighLength, thighs, knees, calves, ankles, footLength, footWidth,
  arch), Arms (armLength, upperArms, forearms, wrists, handSize), Head
  (neckLength, neckWidth, headSize). Height runs 145–210 cm, the rest −100..100
  percent. `configure()` maps them into **MHR identity coefficients**
  `id[0..12]`, `id[20..24]`, `id[40]` and **MHR model parameters**
  `p[139..153]` (spine/neck length, shoulder width, arm lengths, hands, hip
  width, leg lengths, ankle/foot length) with cross terms and easing.
- [`src/body/shape.js`](https://github.com/azakhary/humanoit/blob/29ef3b4d429ff6211194d36fe369158e784d0e1c/src/body/shape.js)
  adds local analytic chest/bust, thigh/knee/calf/ankle, arm, neck edits on top;
  [`src/body/regions.js`](https://github.com/azakhary/humanoit/blob/29ef3b4d429ff6211194d36fe369158e784d0e1c/src/body/regions.js)
  derives torso/limb/hand/foot/neck masks from skin weights and joint-index
  ranges.
- **Licence:** Humanoit's MIT licence covers its original code; **models, data,
  artwork and third-party material are excluded** and need their own terms
  ([`LICENSES.md`](https://github.com/azakhary/humanoit/blob/29ef3b4d429ff6211194d36fe369158e784d0e1c/LICENSES.md)).
  MHR is Apache-2.0. A port of the mapping needs the MIT notice; no Humanoit
  assets need to be copied.
- Local [body-controls.md](../body-controls.md) §7 already names the exact
  blocker: "the mapping control → MHR identity array indices and skeleton
  anchors is not available in our data". The source above supplies it.

### 1.5 Anatomy detail and reference licensing status

- MHR's untextured clay has **no nipple/areola relief and no genital surface**;
  Humanoit Petite is a smooth closed reference; Humanoit Lean has more surface
  detail but 264 welded boundary edges, 132 non-manifold edges and baked
  string geometry. [humanoit-anatomy-review.md](../humanoit-anatomy-review.md).
- The local `V_and_A` / `penis_simple` blends are **reference only,
  licence-unresolved** (no LICENSE/README; informal creator pages, not SPDX);
  see [anatomy-reference-tools.md](../anatomy-reference-tools.md). Rosebud and
  Tripo-sourced anatomy are also not independently cleared.
- `BodyParts3D` is **CC BY 4.0** (attribution required; one adult male model);
  Z-Anatomy's own content is **CC BY-SA 4.0** (share-alike; avoid mixing into
  proprietary assets). OpenSim's full-body model is research-community work
  with its own terms. SMPL / SMPL-X / STAR are research-only without a
  commercial licence (Meshcapade); CAESAR is a commercial anthropometric dataset.
- Blender Studio **Human Base Meshes v1.4.1** is **CC0** (49 MB, updated
  2025-01-20) and usable as a sculpt base; MPFB2's code is GPLv3 with core
  assets CC0 (usable from the authoring side only).
- City Sample Crowds is **reference/calibration only: do not redistribute**
  ([city-crowd-reference.md](../city-crowd-reference.md)).

### 1.6 Two read-only probes run for this note (in `/tmp`, not in the repo)

Downloaded the small official release archives to `/tmp` only; nothing was
added to the repository or to any asset folder.

**(a) `mhr-assets-v1-common.zip`** — 241,332 B, sha256
`e8fa874ccdaa12a87ee830d5aac84581c68bde6dceb919836d75c39671c05724`; contains
`rig.npz` (4,517,218 B, 22 npy members). Parsed headers and `parameter_names`:

| fact | value |
| --- | ---: |
| `parameter_names.npy` | `<U24`, 321 names |
| indices 0–135 | 136 pose parameters (`spine0_rx_flexible`, `r_elbow_bend`, finger rotations ...) |
| indices 136–203 | 68 skeleton parameters: 6 `*_length_flexible` (spine, neck, shoulder_width, arm_length, hip_width, leg_length) + 62 `scale_*` (eye, spine, neck, shoulder, uparms, lowarms, hands, hip w/h/d, uplegs, lowlegs, knee_knock, ankle_height, foot_length, finger lengths/offsets) |
| indices 204–320 | 117 `blend_N` names, 45 identity + 72 expression by MHR's documented order (the names are generic) |
| `joint_names.npy` | 127 joints (incl. `body_world`) |
| `parameter_transform.npy` | (889, 321) — 127 joints × 7 components × 321 parameters |
| `limit_min/max.npy`, `limit_parameter_index.npy` | 198 limit rows — usable to bound skeleton controls |
| masks | `pose_parameters`, `rigid_parameters`, `scaling_parameters`, `active_joints` (321/321/321/127 bool) |

**(b) `mhr-assets-v1-lod1.zip`** — 24,270,756 B, sha256
`2ce8cb91de90873ec80813a0c587344738496819ba3f09fefbc5393c40dc6e2e`; contains
`lod1.npz` (692,136,722 B uncompressed) with 10 arrays:
`shape_vectors` (117, 18,439, 3) f32 25,888,484 B (plus header),
`corrective_blendshapes` (3000, 18,439, 3) f32 **663,804,128 B**,
`base_shape` (18,439, 3) f32, `faces` (36,874, 3) i32,
`texcoords` (19,455, 2), `skin_weights`/`skin_indices` (18,439, 8),
`schema_version` and `lod` scalars.

`shape_vectors[0..19]` max displacement is exactly the starter's 20 body
morph maximum ×100 (3277.50 mm vs 32.78 mm, 1257.54 vs 12.58, … 95.46 vs 0.95).
So our "Body - MHR body 01..20" morphs **are** the first 20 identity shapes,
with a centimetre/metre factor (npz appears to be cm; confirm via the
UV-split nearest-vertex map before reading values). The pose-corrective array
is far too large to ship naively — its sparse evaluation path is the point of
the MHR corrective network, not a straight dense blendshape table.

**Interpretation:** A1 is not speculative. The data is already in the
starter for the identity half; only the parameter→joint transform (68 skeleton
parameters) and semantics are new.

---

## 2. Scoring rubric used in the table

- **Gate 0 — licence/provenance.** Ship-usable licence must exist, or the
  item can only be a reference/authoring input. Unclear = no ship.
- **Gate 1 — correctness.** A concrete numerical comparison to an independent
  or authoritative reference (official MHR evaluator, ANSUR II held-out
  measures, known-geometry analytic test, Houdini reference capture).
- **Gate 2 — gap reach.** Does it move a named gap: body-type range, age,
  muscle, limb silhouettes, anatomical detail?
- **Gate 3 — Rust fit.** Prefer pure `foreplay-persona` evaluation with no
  Python at runtime. Authoring-side Python (Blender) is acceptable and
  expected.
- **Gate 4 — optionality.** Anatomical detail must be an optional,
  separately-cleared layer that defaults off; static body-type parity must not
  depend on it.

Cost is **engineer-weeks for one engineer, including tests, excluding review
latency**. Rust feasibility: **high** = pure Rust, small data, deterministic;
**medium** = offline authoring/baking plus modest Rust evaluator; **low** =
large solver, heavy dependencies. Verdicts: `adopt now (T1–T3)`, `prototype`,
`later`, `reference only`, `rejected`.

---

## 3. Comparative table — 23 distinct approaches

Links are in the approach names; details and exact wording for the top rows
follow in §4. All external sources accessed 2026-12-20.

| # | Approach (links) | Method in one line | Data / licence | Rust | Cost wk | Measurable go/no-go | Verdict |
| --- | --- | --- | --- | --- | ---: | --- | --- |
| A1 | [MHR v1.2.2 native static identity + 68 skeleton transforms](https://github.com/facebookresearch/MHR/releases/tag/v1.2.2) | evaluate 20 body PCA shapes (already in starter) and `rig.npz`'s 68 joint-length/scale parameters at rest | MHR release, Apache-2.0; already owned | high | 2–3 | vs official MHR LOD1, 32 sampled identity/skeleton vectors: max vertex error ≤ 0.5 mm; ≤ 5 ms/eval; 0 NaN | **adopt — T1** |
| A2 | [Humanoit 29-control macro mapping](https://github.com/azakhary/humanoit/blob/29ef3b4d429ff6211194d36fe369158e784d0e1c/src/body/parameters.js) | map 29 named controls → MHR `id[0..12,20..24,40]` and `p[139..153]`; port formula | Humanoit code MIT (keep notice); MHR Apache | high | 1–2 | Rust ↕ JS mapping ≤ 1e-6; 29/29 controls move expected measure; MHR vertex parity ≤ 0.5 mm on 10 presets | **adopt — T2** |
| A3 | [ANSUR II held-out calibration](https://www.openlab.psu.edu/datasets/ansur2/) | 93 measures / 6,068 adults; fit MHR to 6 measures, score 8 held-out girths & lengths | ANSUR II public US Army data (cite; not civilian-representative) | high | 2–3 | 40 subjects: held-out median ≤ 3 %, P90 ≤ 6 %, stature ≤ 1 cm; all latent within [-3,3] | **adopt — T3** |
| A4 | [SMPL-Anthropometry](https://github.com/DavidBoja/SMPL-Anthropometry)-style plane-cut measurement | mesh plane cuts; hull/geodesic girth; MHR skeleton landmarks; map definitions to ANSUR | own code; algorithm literature | high | 1–2 | ≤ 0.5 cm bias on 5 analytic girth standards; repeatable; 12 named measures present | adopt with A3 |
| A5 | Measurement→latent inverse (ridge / GP) | sample MHR + measure, fit map from 8 measures to 20 identity + skeleton scales; author from tape values | own; MHR Apache | high | 2–3 | 5-fold held-out RMSE ≤ 1.5 cm on 8 girths; latents remain within range | prototype after A1–A3 |
| A6 | [Delta Mush](https://dl.acm.org/doi/10.1145/2614106.2614144) / [Blender Corrective Smooth](https://docs.blender.org/manual/en/latest/modeling/modifiers/deform/corrective_smooth.html) | Laplacian "delta" smoothing of the skinned result; preserves rest detail | algorithm paper; Blender code GPL (do not copy code) | high | 1–2 | elbow/knee 90°: cross-section area loss vs LBS cut ≥ 50 %; ≤ 1 ms; no growth > 2 mm | prototype (pose) |
| A7 | [MHR sparse pose correctives](https://arxiv.org/html/2511.15586v3#S3.SS4) / RBF distillation | per-joint local MLP → sparse corrective basis (paper eq. 4–5); or RBF from sampled joint-angle states | MHR release Apache | medium | 2–4 | 20 % held-out joint-angle combos: ≤ 1 mm vertex RMSE vs official MHR | after A1 |
| A8 | Muscle-group fields from skin-weight masks ([Humanoit regions.js](https://github.com/azakhary/humanoit/blob/29ef3b4d429ff6211194d36fe369158e784d0e1c/src/body/regions.js)) | MHR joint anchors + weights + region masks → 8 named per-muscle fields, appended controls | Humanoit MIT; MHR Apache | high | 2–4 | 8 masks ≥ 95 % region precision; cross-talk < 1 %; +1 cm girth response verified | prototype — wave 3 |
| A9 | [Anatomy Transfer](https://hal.sorbonne-universite.fr/INRIA2/hal-00862502v1) + [BodyParts3D](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/desc.html) | landmark + harmonic transfer of atlas muscles/bones to MHR; derive masks/fiber fields or optional layer | BodyParts3D CC BY 4.0 (attribute); Z-Anatomy CC BY-SA 4.0 (avoid mixing) | medium | 4–8 | 10 landmark transfer mean ≤ 5 mm, P95 ≤ 15 mm; 100 % mask coverage | later / reference |
| A10 | Original clean-room detail patch (nipple/areola, genital), optional off | own sculpt (CC0 base allowed), BVH attach, weight transfer, garment hide mask | original work; local tools/Rosebud/Lean are not licensed (reference only) | medium | 6–10 | clearance first; boundary 0; 0 penetration over 9 poses; ≤ 4k tris per patch; deterministic toggle | later — optional |
| A11 | Age / ptosis / soft-tissue age fields | age-driven upper/lower pole changes, glute ptosis, laxity etc.; needs aged reference | **no adequate local/public 3D data**; ANSUR age trend only | medium | 3–6 | gate 0: ≥ 2 age references acquired; then ≥ 3 sag-sign landmarks + silhouette change | defer pending data |
| A12 | Fat-distribution (android/gynoid) field | WHR-driven abdomen vs hip/thigh field on top of body-fat | anthropometric literature; ANSUR; own | high | 2–3 | WHR target ± 0.02; waist/hip ± 0.5 cm; no limb change | prototype after A1 |
| A13 | [MakeHuman / MPFB2 CC0 target ladder](https://github.com/makehumancommunity/mpfb2/blob/master/script_samples/02_working_with_modeling_targets.py) | macro age/weight/muscle/proportion targets as independent measurement reference | assets CC0; code GPLv3 (authoring only) | high (data) | 1–2 | 5 presets: reproduce target measures within 2 cm | calibration reference |
| A14 | [UMA DNA slider architecture](https://github.com/umasteeringgroup/UMA) | named DNA sliders + bone scaling/weights; architecture study | MIT | n/a | 1 | design review only; no runtime dependency | reference |
| A15 | [Blender Studio Human Base Meshes v1.4.1](https://www.blender.org/download/demo-files/) | CC0 quad base meshes for original sculpting/detail base | CC0; 49 MB | n/a | 1–2 | hash recorded; only CC0-derived geometry enters | authoring reference |
| A16 | Procedural skin microdetail (normal/height) | wrinkle/pore/cavity maps (existing `skin_microdetail`) | own; not geometry | high | 1–2 | never counted as anatomy geometry; no silhouette change | not a body-type fix |
| A17 | [Houdini Vellum layered tissue](https://www.sidefx.com/docs/houdini/muscles/overviewvellum.html) | muscle → tissue (core+fat) → skin tet layers; slide attachments; fiber scaling; ARAP volume | SideFX docs (reference); Houdini proprietary | low | 6–10 | match 4 s hop reference: frequency ± 15 %, volume drift < 5 %, no penetration | defer |
| A18 | [Stable Neo-Hookean flesh](https://dl.acm.org/doi/abs/10.1145/3180491) | nonlinear tet FEM with robust volume preservation | paper; own solver | low–med | 6–10 | volume error ≤ 3 % at 50 % compression; stable at 120 Hz; cost budget met | defer |
| A19 | [XPBD small steps](https://dl.acm.org/doi/abs/10.1145/3309486.3340247) + [meshless shape matching](https://dl.acm.org/doi/abs/10.1145/1186822.1073216) | cheap particle softbody; shape-matching goal positions; no tet mesh | papers; [Ten Minute Physics](https://github.com/matthias-research/pages) is permissive | high | 1–3 | 600 steps @ 60 Hz stable; volume ≥ 95 %; ≤ 2 ms / 2k particles; freq ± 15 % | prototype after static |
| A20 | [Implicit skinning](https://dl.acm.org/doi/abs/10.1145/2461912.2461960) | implicit surface skinning: contact + muscular bulge | paper | medium | 4–8 | contact/bulge vs reference; budget acceptance | defer |
| A21 | SMPL / SMPL-X / STAR / CAESAR | alternate statistical body model or external validation | **research-only licences**; CAESAR commercial | n/a | — | no ship without commercial licence | blocked / reference |
| A22 | Generative 3D anatomy detail (Tripo etc.) | text/image → mesh | provenance unclear, stochastic | low | — | provenance + determinism gate fails | rejected |
| A23 | Somatotype / WHR labels (Heath–Carter) | classify measures into endo/meso/ectomorph labels | public method literature | high | 1 | label↔geometry correlation only; not a control | optional UI diagnostic |

### Screened out on purpose

- **SMPL/SMPL-X/STAR (A21)**: the licences are research-only; commercial use
  needs a Meshcapade licence. Their *measurement algorithms* (plane-cut
  girths, landmark definitions) can be reimplemented from the literature; do
  not add the model or code as a dependency. See
  [SMPL](https://smpl.is.tue.mpg.de/) and
  [STAR](https://is.mpg.de/ps/code/star-a-sparse-trained-articulated-human-body-regressor).
- **CAESAR / 3D scan PCA (Allen et al. 2003)**: commercial dataset; also a
  second statistical model would duplicate MHR. MHR's own 20 body
  components already are a 7,110-scan PCA.
- **Generative 3D (A22)**: not deterministic, provenance unclear. Could only
  be a *reference* for an original sculpt, never a shipped step.
- **Local SmutBase blends / Rosebud / Tripo anatomy**: design evidence only; no
  licence chain. Do not copy topology, weights, names, scripts or meshes.
- **Normal-map-only detail (A16)**: useful for skin, but cannot satisfy
  geometric garment clearance; never count it toward "anatomy complete".

---

## 4. Deep dive on the choices that follow directly from local evidence

### A1 — MHR v1.2.2 native static identity + 68 skeleton transforms (T1)

**Method.** Re-author the starter from the official release with
`rig.npz` (already downloaded; §1.6). Evaluation is:

```
X_rest(β, s) = base_shape + Σ_{i=0..19} β_i · shape_vectors[i]            (body only)
joint_local(j) = offset_j · (rot_j · scale_j(parameter_transform · [pose; skeleton]))
```

The 20 body shapes are already cooked into the GLB. The missing part is the
68 skeleton parameters (six `*_length_flexible` + the `scale_*` set) and the
parameter→joint transform. Keep identity and skeleton separate in our API
(they are separated in MHR on purpose). This is the baseline against which
any analytic field should be calibrated.

**Data/licence.** Apache-2.0. Carry `LICENSE-MHR.txt`; record the exact
release asset digests in the receipt. Derived data may be committed if small,
with the notice; the 692 MB LOD1 npz must not be checked in.

**Rust feasibility.** High. `parameter_transform.npy` (889×321 f32), limits
(198), joint names/parents/offsets/prerotations are small. Authority for
linear algebra is already in the workspace (`bevy_math`). Proposed new module:
`crates/foreplay-persona/src/mhr_identity.rs` (new file; no edit in this
research pass). Add an `MhrIdentityFrame { identity: [f32; 20], skeleton:
[f32; 68] }` (or boxed slices) plus `evaluate_mhr_rest(&base, &frame) ->
Result<...>` to produce a rest `BodyControlBase` for the existing
`evaluate_body_controls` pipeline.

**Cost.** 2–3 engineer-weeks: authoring cook/verification ~3–4 days, Rust
evaluator ~4–5 days, tests/range docs ~2–3 days. Shared with existing
`BodyControlBase` checksum gating in `body_controls_base.rs`.

**Go/no-go.**
1. Neutral identity/skeleton = starter neutral within 1e-4 mm (same source).
2. 32 vectors: single-axis ±1σ for each of 20 body identity + 12 random
   mixed identity/skeleton combinations; compare to the official MHR LOD1
   evaluator on the same vertex order after UV-split mapping. **Max vertex
   error ≤ 0.5 mm**, no NaN, deterministic.
3. Every one of the 20 identity controls moves ≥ 500 vertices; every skeleton
   parameter has a documented finite effect (joint offset change) and the
   sign matches the named direction (e.g. `scale_uplegs` grows both thighs).
4. Per-eval budget **≤ 5 ms** at 19,455 vertices on the dev Apple-silicon
   machine (measure median of 1000).
Fail any of 1–2 → do not claim body-type parity; fix or revert.

**Risks.** Vertex ordering (UV splits) makes direct comparison awkward: build
the 18,439→19,455 map once and check that the starter's 20 sparse targets are
the same vectors (they already match in magnitude — §1.6). Unit factor: the
npz shape vectors appear to be 100× the GLB metres; make it explicit in the
cook receipt. 68 skeleton parameters include foot/finger scales not needed in
v1; document which are enabled vs left at default.

### A2 — Humanoit 29-control macro mapping over MHR (T2)

**Method.** Port only the *formula* from Humanoit's `configure()` and
`controls` metadata (MIT, pinned revision) into a new optional driver:

```
u  = Controls29 (height 145..210, everything else -100..100 / 100)
id = f(u)      // identity[0..12, 20..24, 40]
p  = g(u)      // model params 139..153 (spine/neck/shoulder/arm/hand/hip/leg/foot scales)
```

The mapping includes nonlinear pieces (e.g. fullness sign-dependent
coefficient, rib-cage shoulder easing, waist-driven arm opening). The arm
opening is a *pose* effect, so keep only the identity/skeleton part in the
rest-shape pass; pose belongs to the existing pose path. This is the cheapest
way to give the body a named "body type" vocabulary (height/frame/fullness/
muscle + region controls) that sits on real MHR statistics instead of
independent analytic guesses.

**Data/licence.** Humanoit code MIT; keep its copyright/permission text in a
NOTICE for the ported mapping. Do not import its character models/artwork or
`public/body` assets (LICENSES.md excludes them). MHR Apache.

**Rust feasibility.** High — pure arithmetic on 29 inputs. Cost 1–2 weeks
including a JS/Rust fixture generator.

**Go/no-go.** (a) 1,000 random + 29 axis vectors: Rust mapping equals upstream
JS (`p`, `id`) within 1e-6 in f64; (b) after MHR evaluation, every control
moves its expected measurement (sign table: e.g. taller `height` ↑ stature,
`muscle` ↑ arm/thigh girth, `frame` ↑ shoulder/hip widths) — 29/29; (c) 10
presets (default, petite, athletic, heavier, tall, short...) render identical
to the upstream Humanoit→MHR path within 0.5 mm once the same MHR evaluator is
used. If (a) holds but (b) has ≤ 2 misses, tune only those two; otherwise do
not ship the layer.

**Design caution.** Do not add these 29 as duplicates inside the current
128 names (`proportions.height` etc. already exist). Recommend a separate
`MhrIdentityState`/`MhrBodyTypeState` attached beside `body_controls` (schema
bump, or a new optional `CharacterDocument` field), with a later UI merge that
shows one row per concept. One source of truth: the true state is the MHR
identity/skeleton vector; the 29 controls are a *view* on top of it, and the
existing 128 control ids stay untouched and authoritative for their regions.
If the lead wants only one vocabulary, the alternative is to map the 29
macro names to preset setters of existing controls — but that throws away
MHR's statistical basis and is not recommended.

### A3 + A4 — independent anthropometric measurement and ANSUR II validation (T3)

**Method.**

1. **Measurement operator (A4).** In Rust, add a pure measurement module:
   skeleton landmarks (stature, acromion, elbow, wrist, knee, ankle), mesh
   plane cuts normal to the limb/torso axis at landmark-relative positions,
   girth = perimeter of the cross-section hull or boundary loop, plus
   geodesic perimeter variant. This is the same family as
   [SMPL-Anthropometry](https://github.com/DavidBoja/SMPL-Anthropometry) but
   reimplemented for the MHR topology. Name → definition table must match
   ANSUR II's measurer's handbook (e.g. waist at natural waist, not navel).
2. **Calibration data (A3).** [ANSUR II](https://www.openlab.psu.edu/datasets/ansur2/)
   public CSVs: 93 measures, 4,082 male + 1,986 female adult US military,
   2012. Units mm except mass (hectograms). It is not a civilian
   representative sample; use it for shape *ordering and ranges*, not as a
   universal body claim. A secondary public check is NHANES III anthropometry
   (US CDC, public domain).
3. **Held-out protocol.** Pick 40 subjects stratified by sex and stature;
   fit MHR identity (20) + relevant skeleton scales to 6 input measures
   (stature, chest, waist, hip, shoulder, arm length); predict 8 held-out
   girths/lengths (neck, thigh, calf, biceps, forearm, wrist, knee, elbow)
   and silhouette. Report median/P90 absolute and relative error.
4. **City Crowds ladder** becomes one reference profile among several, not
   the only validation. Re-fit presets against this calibration only after
   the independent check exists.

**Data/licence.** ANSUR II is public US Army data: cite the report / maintain
the original source link and don't redistribute raw rows if the source terms
are unclear; derived percentile tables are safer. NHANES is public domain.
No geometry assets.

**Rust feasibility.** High. Cost 2–3 weeks for the operator and protocol,
plus 1–2 weeks to run fits and integrate perms. Fitting itself can be
authoring-side Python; the Rust part is the evaluator + measurement operator.

**Go/no-go.** (a) Operator bias ≤ 0.5 cm vs a known analytic girth standard
(cylinder/ellipsoid) and reproducible to 1e-6; (b) on 40 ANSUR subjects the
held-out median relative error ≤ 3 %, P90 ≤ 6 %, stature error ≤ 1 cm;
(c) at most 2 of the 8 held-out measures worse than 8 % (identify and
document them). Failing (b) is a legitimate no-go for "broad body-type
parity": the fix is a new basis term, not a loosened threshold.

**Why it is top 3.** Without it, the only current numeric "validation" is the
six City Crowds presets, which the local report itself calls "by construction".
This approach converts the 128 controls and MHR basis into a falsifiable
claim.

---

## 5. Layered design the evidence points to

Predictable, low-conflict ordering (all numbers are *proposed* semantics for
the brief, not implemented code):

```
Layer 0   MHR identity (20) + skeleton transforms (68)   ← statistical truth, optional defaults 0
Layer 1   existing 128 BodyControlState analytic deltas  ← unchanged names, bounds, units
Layer 2   optional muscle-group fields (new ids)          ← later, appended only
Layer 3   optional original anatomical detail patch       ← off by default; own licence/provenance
Pose      skinning (existing) → pose correctives (A7)     ← after static parity
Dynamics  secondary motion profile (exists) → soft tissue ← last
```

Invariants:

- **Neutral no-op**: a state with all zeros / no identity frame returns the
  base vertices bit-identically (existing contract in
  [body-controls.md](../body-controls.md) §4). Layer 0 default 0 must be a
  no-op; its base change requires a new `BodyControlBase` plus the reference
  measurement values for that new base, not a silent edit of `reference_measurements`.
- **Determinism**: same frame + same control state → byte-identical vertex
  output; no random sampling at runtime.
- **One source of truth**: `MhrIdentityFrame` + `BodyControlState` are the
  only body shape inputs; presets are serialized states, never separate
  geometry. `CharacterDocument` gets new optional fields, never a parallel
  body state.
- **MPL runtime crates** must not gain GPL code. Data (not code) from MHR
  Apache / Humanoit MIT is fine with notices. The existing `foreplay-persona`
  crate is MPL-2.0; the authoring side may be Python.
- **No claims beyond the gate**: "MHR-style body-type range" only after A3's
  held-out metrics pass; "anatomy detail" only after its own gate; "soft
  tissue" only after motion reference agreement.
- **Budget**: 20-body shapes are 20 × 18,439 × 3 f32 = 4.4 MB dense (the
  starter already stores them sparse, ~9.3k vertices each). Skeleton
  transform data is ~1.1 MB f32 + 4 KB limits. The 663 MB pose-corrective
  tensor is **not** to be shipped naively; use the sparse MLP or skip pose
  correctives in v1.

Suggested new paths (proposal only; not created by this pass):

- `crates/foreplay-persona/src/mhr_identity.rs` — frame, bounds, rest
  evaluation, unit tests with fixed fixtures.
- `crates/foreplay-persona/src/mhr_measure.rs` — measurement operator (A4).
- `scripts/cook_persona_mhr_identity_v122.py` — digest-verified, authoring-only.
- `docs/persona/body-controls-mhr-identity.md` + JSON receipts — after wave 1.
- test fixture: `docs/persona/research/mhr-identity-parity.json` or a test
  data file small enough to commit, generated from the official reference.

---

## 6. Next implementation brief (ordered; sizes are estimates)

### Wave 0 — verification probe (≈ 1 day, no app changes) — **the first step**

See §7 for the exact acceptance.

### Wave 1 — MHR static identity + skeleton (3–4 engineer-weeks total incl. wave 0)

- Add LOD1 name/range tables: 20 body identity axes, 68 skeleton params,
  their joint targets and min/max; record the source digests.
- Rust rest evaluator (`mhr_identity.rs`); keep existing `evaluate_body_controls`
  untouched. Feed the evaluated rest base into it.
- Store a small parity fixture: 32 official reference vertex sets sampled by
  identity/skeleton; compare byte-exact to within 0.5 mm in CI.
- Unit tests: neutral; 20-axis monotonic reach; skeleton sign tests; range
  validation; NaN rejection; determinism; ≤ 5 ms/eval.
- Add a new example/probe to list the 20 body shapes' before/after silhouette
  area and seven `BodyMeasurements` fields (reuse the existing probe shape).
- Document the units (the 100× npz→GLB factor) and the one-to-one vertex map.

**Exit:** parity gate is green; every skeleton param has a finite documented
effect; no existing body-control test changes unless intended.

### Wave 2 — semantic body type + independent validation (4–6 engineer-weeks)

- Port the 29-control mapping (A2) with MIT notice; add `MhrBodyTypeState`
  (schema bump) or a clearly named optional field. Do not rename or renumber
  the 128 ids.
- Replace the six "preset = set all five measurements to target" with a fitted
  target state. Keep the old table as a measurement regression test.
- Add the measurement operator (A4) and ANSUR II harness (A3): at least 40
  held-out subjects, report median/P90 error; publish `docs/persona/research/ansur-validation.json`
  (or similar, derived numbers only).
- Add at least one limb-silhouette target (thigh, calf, biceps, neck) to the
  ladder; add heavier tiers only after deciding to extend girth bounds (the
  current ±30/±25 cm limits block them).
- **Exit:** A3 threshold passes; 29 controls each map to a visible change;
  all existing `body_controls` tests still pass; `BodyControlState` default
  is still the neutral identity.

### Wave 3 — original optional anatomy detail (4–8 engineer-weeks; separate)

1. **Muscle-group fields (A8)** first because they use only data we already
   have (MHR joint weights and Humanoit's MIT masks): 8 named groups
   (e.g. quadriceps, hamstrings, gluteus, gastrocnemius/soleus, deltoid,
   pectoralis, latissimus, biceps/triceps). Append new ids, new group; test
   region localisation and cross-talk; no seam/garment claims yet.
2. **Original clean-room detail patch (A10)**: separate optional layer,
   default off. Own topology; attach via closest-point BVH on rest surface,
   weights via local transfer; hide mask driven by the garment cover; boundary
   0/non-manifold 0; no host penetration over the nine-pose set; triangle
   budget ≤ 4k per patch. Keep the local SmutBase tools as *reference only*
   until a licence record exists. Use BodyParts3D (CC BY 4.0) as anatomical
   reference at most and record attribution; do not copy its meshes into the
   shipped layer unless the CC-BY notice/attribution is accepted.
3. **Do not** touch `build.muscle_mass` global behaviour until the group
   fields exist; don't hide detail behind the breast sliders.

### Later, only after static parity is signed

- A7 pose correctives (up to 1 mm parity; sparse MLP path; do not ship the
  3000×18,439×3 dense tensor).
- A6 Delta Mush as a cheap quality stopgap if LBS collapse appears.
- A19 XPBD/shape-matching cheap soft tissue prototype; then A17/A18 only if a
  reference capture (e.g. the existing 4 s hop calibration clip) needs it.
- A11 age soft tissue and A12 fat distribution once reference data exists.

---

## 7. First step — a one-day, read-only probe

Goal: turn "we have 20 identity morphs with generic names" into "we know
exactly what our starter has, what official MHR adds, and whether it reaches
the ladder".

Already done in this research pass:

1. Downloaded `mhr-assets-v1-common.zip` and `mhr-assets-v1-lod1.zip`
   to `/tmp` (SHA-256 checked against the release API:
   common `e8fa874c…5724`, lod1 `2ce8cb91…dc6e2e`; `assets.zip`
   `e4f4f205…d6b94` is the starter's source digest).
2. Listed all 321 `parameter_names` (136 pose / 68 skeleton / 117 blend),
   the 127 joint names, the (889, 321) transform shape, and the 198 limits.
3. Confirmed the starter's 20 body morph magnitudes equal
   `shape_vectors[0..19]` × 1/100 (e.g. 3277.50 mm vs 32.78 mm).
4. Confirmed the LOD1 corrective tensor is huge (663.8 MB) and must not be
   included by default.

Remaining probe (proposed script, authoring-only, no repo asset changes):

1. Build the 18,439 → 19,455 vertex correspondence from the starter (its 1,016
   UV-split copies) and assert equality of `shape_vectors[0..19]` (after the
   100× unit fix) with the starter's `Body - MHR body 01..20` within float
   rounding. Report max error.
2. Evaluate official MHR LOD1 (release's PyTorch-only `mhr` path or a pure
   numpy eval of the parameter transform + LBS) at default, then for the six
   City Crowds target vectors: solve least-squares for the 20 identity
   coefficients plus the relevant skeleton scales within the published
   min/max (or ±3σ), and report residuals in cm for stature/chest/waist/hip/
   shoulder/upper-arm/lower-arm.
3. If at least 5 of 6 targets fit with torso/height residual ≤ 2 cm and
   shoulder/arm residual ≤ 2 cm, wave 1 passes its purpose gate. If not,
   list which target is unreachable and add the corresponding existing
   `measurements.*` control to the fit before judging.
4. Write the numbers into the existing style of
   `city-crowd-body-shape-ladder-comparison.json` (separate new file, no
   asset bytes) so the claim becomes reviewable.

**Explicit non-goals for the first step:** no morphological claims, no
shipping code path, no MHR npz in the repo, no licence change, no rename of
existing controls, no anatomy sculpt.

---

## 8. Open decisions for the lead

1. **Control surface**: may we add an optional `MhrIdentityFrame` /
   `MhrBodyTypeState` beside `body_controls` (schema bump), or do you want
   the 29 macro controls folded into the 128 registry? §5 recommends a
   separate layer; current 128 names/bounds are stable and should not be
   renamed.
2. **Size/packaging**: the 20-body shapes already exist in the GLB. Do you
   accept a roughly 4–5 MB optional MHR identity/skeleton data file (plus
   notices) in the shipped bundle, or stay sparse/authoring-only?
3. **Pose correctives**: is the 0.5 mm static parity target enough for this
   wave, with pose correctives deferred (recommended), or must the visual
   pose match be in scope now?
4. **Anatomy detail**: is your intent a *fully original* (no atlas meshes)
   layer? If CC-BY attribution is acceptable, BodyParts3D (adult male) is the
   cleanest reference; we still would not ship its meshes as the detail
   layer without a deliberate provenance decision.
5. **Validation data**: may we use ANSUR II public data and derived stats for
   calibration? If yes, the first numeric claim should replace the
   "by construction" City Crowds evidence at the earliest opportunity.

---

## 9. Evidence index

### Local evidence read for this note

- [super-persona-status.md](../super-persona-status.md) — current gates,
  verified list, stale-claim list.
- [body-controls.md](../body-controls.md) — 128-control registry, evaluation
  path, probe results, §7 gap table.
- [body-controls-city-crowds.md](../body-controls-city-crowds.md) — hand-only
  `_body` finding, outfit-shell provisional ladder, construction-only caveat.
- [city-crowd-body-shape-ladder.json](../city-crowd-body-shape-ladder.json) /
  [comparison JSON](../city-crowd-body-shape-ladder-comparison.json) — six tiers,
  derived numbers only.
- [mhr-native-starter.md](../mhr-native-starter.md) — LOD1 cook, counts,
  explicit "native parameter transform, pose correctives ... remain open".
- [humanoit-anatomy-review.md](../humanoit-anatomy-review.md) — topology
  audit, "anatomically complete" checklist, Rosebud/SmutBase licence findings.
- [anatomy-reference-tools.md](../anatomy-reference-tools.md) — local blends,
  rig budgets, licence unclear.
- [humanoit-superpersona-review.md](../humanoit-superpersona-review.md) and
  [humanoit-project-intake.md](../humanoit-project-intake.md) — pinned
  Humanoit revision and asset boundaries.
- [city-crowd-reference.md](../city-crowd-reference.md) — Crowds licence
  boundary ("reference/calibration only; do not redistribute").
- [secondary-motion.md](../secondary-motion.md), [jiggle-moonshots.md](../jiggle-moonshots.md) —
  current opt-in secondary motion; no static soft tissue.
- [super-persona-gap-audit.md](../super-persona-gap-audit.md) — coverage gap.
- Local starter receipt (`/Users/xmacbookm5/Projects/persona/Persona-Native-Starter/receipt.json`):
  `pose_correctives: false`, counts and source digest.
- `rig.npz` and `lod1.npz` headers (read-only `/tmp` downloads; §1.6).

### External sources (accessed 2026-12-20)

- MHR project / paper / release:
  <https://github.com/facebookresearch/MHR> ·
  <https://arxiv.org/html/2511.15586v3> (sections 3.1–3.4) ·
  <https://github.com/facebookresearch/MHR/releases/tag/v1.2.2> ·
  <https://github.com/facebookresearch/MHR/blob/main/LICENSE> (Apache-2.0).
- Humanoit:
  [29 controls](https://github.com/azakhary/humanoit/blob/29ef3b4d429ff6211194d36fe369158e784d0e1c/src/body/parameters.js) ·
  [shape fields](https://github.com/azakhary/humanoit/blob/29ef3b4d429ff6211194d36fe369158e784d0e1c/src/body/shape.js) ·
  [regions](https://github.com/azakhary/humanoit/blob/29ef3b4d429ff6211194d36fe369158e784d0e1c/src/body/regions.js) ·
  [LICENSES.md](https://github.com/azakhary/humanoit/blob/29ef3b4d429ff6211194d36fe369158e784d0e1c/LICENSES.md).
- Anthropometry:
  [ANSUR II (OpenLab PSU, data + reports)](https://www.openlab.psu.edu/datasets/ansur2/) ·
  [ANSUR II summary report PDF](https://tools.openlab.psu.edu/publicData/ANSURII-TR15-007.pdf) ·
  [NHANES III anthropometry (CDC, public domain)](https://stacks.cdc.gov/view/cdc/53134).
- Statistical body models:
  [SMPL](https://smpl.is.tue.mpg.de/) ·
  [STAR](https://is.mpg.de/ps/code/star-a-sparse-trained-articulated-human-body-regressor) ·
  [SMPL-Anthropometry](https://github.com/DavidBoja/SMPL-Anthropometry) ·
  Allen et al., "The space of human body shapes" (ACM TOG 2003).
- Deformation / anatomy:
  [Implicit skinning (ACM TOG 2013)](https://dl.acm.org/doi/abs/10.1145/2461912.2461960) ·
  [Delta Mush (SIGGRAPH 2014 Talks)](https://dl.acm.org/doi/10.1145/2614106.2614144) ·
  [Blender Corrective Smooth](https://docs.blender.org/manual/en/latest/modeling/modifiers/deform/corrective_smooth.html) ·
  [Anatomy Transfer (ACM TOG 2013)](https://hal.sorbonne-universite.fr/INRIA2/hal-00862502v1) ·
  [Wilhelms & Van Gelder, Anatomically Based Modeling (SIGGRAPH 1997)](https://history.siggraph.org/learning/anatomically-based-modeling-by-wilhelms-and-van-gelder/).
- Anatomy data / sculpt:
  [BodyParts3D (CC BY 4.0, adult male)](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/desc.html) ·
  [Z-Anatomy (Zenodo, CC BY 4.0 release entry; GitHub repo states CC BY-SA 4.0 for its own content)](https://zenodo.org/records/4953712) ·
  [Blender Studio Human Base Meshes v1.4.1 (CC0)](https://www.blender.org/download/demo-files/) ·
  [MPFB2 (GPLv3 code, CC0 core assets)](https://github.com/makehumancommunity/mpfb2) ·
  [UMA (MIT)](https://github.com/umasteeringgroup/UMA).
- Soft tissue:
  [Houdini Vellum muscles & tissue overview](https://www.sidefx.com/docs/houdini/muscles/overviewvellum.html) ·
  [Vellum Configure Tissue](https://www.sidefx.com/docs/houdini21.0/nodes/sop/vellumconfiguretissue.html) ·
  [Stable Neo-Hookean Flesh Simulation (ACM TOG 2018)](https://dl.acm.org/doi/abs/10.1145/3180491) ·
  [XPBD (MIG 2016)](https://dl.acm.org/doi/10.1145/2994258.2994272) ·
  [Small Steps in Physics Simulation (SCA 2019)](https://dl.acm.org/doi/abs/10.1145/3309486.3340247) ·
  [Meshless deformations based on shape matching (SIGGRAPH 2005)](https://dl.acm.org/doi/abs/10.1145/1186822.1073216) ·
  [Ten Minute Physics (soft bodies, permissive)](https://github.com/matthias-research/pages) ·
  [OpenSim full-body model (Rajagopal et al. 2016)](https://nmbl.stanford.edu/wp-content/uploads/07505900.pdf).
- Reference only / not licensed for ship: local SmutBase blends, Rosebud,
  Tripo/Humanoit character assets, City Sample Crowds; see local reviews.
