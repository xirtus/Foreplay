# Canonical body controls (Super Persona)

Status: **implemented slices + evidence**, 2026-12-20 (round 2 extends the
original 115 ids with 13 MetaHuman-shaped measurement controls and a 27-value
absolute measurement converter; round 10 adds a reference-only City Sample
Crowds body-type preset ladder, see
[body-controls-city-crowds.md](body-controls-city-crowds.md)). This is not a
MetaHuman parity claim. It replaces the missing canonical body-control registry
and the missing evaluated regional controls with a measured, tested
`foreplay-persona` implementation.

Owner: `body-controls` (Super Persona gap closure). Public module:
[`crates/foreplay-persona/src/body_controls.rs`](../../crates/foreplay-persona/src/body_controls.rs).

## 1. What was already there and what was missing

Already in the tree:

- [`body_mhr.rs`](../../crates/foreplay-persona/src/body_mhr.rs): `BodyMeasurements`
  (seven cm fields), `ExtremityProfile` (5 scalars), `PersonaBodyParams`,
  `PersonaBodySolver` (whole-body measurement scaling + sparse shape bases) and six
  calibrated `PersonaBodyPreset`s.
- [`anatomy_phenotype.rs`](../../crates/foreplay-persona/src/anatomy_phenotype.rs):
  `AnatomicalPhenotypeParams` (age, sex spectrum, muscle, fat, bone frame,
  shoulder-to-hip ratio, pelvic tilt, ribcage depth, abdominal distension, posture
  arch, skin elasticity), `SomaUnifiedBodyAdapter`, 24 life-drawing landmarks and a
  segment deformer.
- [`identity_morph.rs`](../../crates/foreplay-persona/src/identity_morph.rs):
  generic sculpt mixing.

Missing before this slice:

- no canonical named registry (units, ranges, defaults, side scope, sign meaning);
- no per-side symmetry convention;
- no breast, glute, hip, calf, hand or foot controls with an evaluated geometric
  effect (`ExtremityProfile` only had global `hand_scale`/`foot_arch`/`toe_spread`);
- no bridge from the six preset tables into one continuous control state;
- no test that every advertised geometry control actually moves geometry.

## 2. Public API

All exported from `foreplay_persona` (module `body_controls`; `lib.rs` adds a
re-export, no existing API changed):

| Item | Meaning |
| --- | --- |
| `BODY_CONTROLS_SCHEMA` | `"foreplay.persona.body-controls/1"` wire schema. |
| `BodyControlId` | 128-variant typed id (the original 115 are unchanged, indices 0–114; 13 `measurements.*` ids appended at 115–127). `Display`/`FromStr` use the canonical dotted name. Serde uses the same name as map key. |
| `BODY_CONTROL_SPECS`, `BodyControlRegistry::{all,get,lookup,in_group,len}` | Static metadata: `name`, `label`, `group`, `unit`, `min`, `max`, `default`, `side`, `summary` (sign convention + effect), plus `is_bilateral`, `is_signed`, `bilateral_pair`, `default_fraction`. |
| `BodyControlGroup` | `Proportions, Age, Build, Breast, Glute, Hip, Calf, Hand, Foot, Measurements`. |
| `BodyControlUnit` | `Centimeter, Millimeter, Percent, Year, Degree, Unitless, Ratio` with `symbol()`. |
| `BodyControlSide` | `Left` (`-X`) / `Right` (`+X`); `sign()`, `opposite()`, `token()`. |
| `BodyControlSymmetry` | `Linked` (default; edits mirror) or `Independent`. |
| `BodyControlState` | Sparse overrides + symmetry. `new/default`, `value`, `is_overridden`, `overrides`, `override_count`, `set`, `reset`, `reset_all`, `set_symmetry`, `mirror_left_to_right`, `validate`, `phenotype`, `from_phenotype`, `from_preset`, `schema`, `symmetry`. Serialises with `schema`, `symmetry`, `values` (name → number). Unknown names, unknown fields, wrong schema version, non-finite values, out-of-range values and asymmetric `Linked` states fail deserialisation. |
| `BodyControlBase` | `{ rest_vertices: Vec<Vec3>, reference_measurements: BodyMeasurements }`; `new(...)`. |
| `BodyControlEvaluation` | `{ vertices, measurements, phenotype, moved_vertices, max_displacement_m }` plus `displacements(base)`. |
| `evaluate_body_controls(&base, &state)` | Deterministic evaluated path; returns `Result<BodyControlEvaluation, BodyControlError>`. |
| `BodyControlError` | `UnknownControl`, `OutOfRange`, `NonFinite`, `Schema`, `SymmetryMismatch`, `InvalidBase`, `NonFiniteMeasurement`, `MissingMeasurement`, `ReadOnlyMeasurement`. |
| `BodyMeasurementId` (27), `BODY_MEASUREMENT_SPECS`, `BodyMeasurementRegistry` | MetaHuman 5.9-shaped absolute measurement table: exact `ue_name` (`Bust Span` …), snake `name` (`bust_span`), captured target / unscaled and height-scaled range, `editable`, mapped `control`. `lookup`, `lookup_ue_name`, `captured_range(height_scaled)`; `BodyControlId::measurement()` is the reverse crosswalk (e.g. `ProportionWaistGirth` → `Waist`). |
| `BodyMeasurementValues` | Complete 27-entry absolute measurement set in cm (`reference(base)`, `get`, `set`, `entries`, `len`); serde over snake-case keys. |
| `BodyControlState::{to_measurements,from_measurements}` | Clean absolute-vs-offset conversion relative to `base`: `to_measurements(base)` = reference profile + mapped offsets; `from_measurements(base, &targets)` returns a default-symmetry state setting only measurement-offset controls. See §3/§4. |

`BodyControlState::set` rejects values outside the inclusive registry range and
does not mutate on failure. `set` mirrors a bilateral edit while `Linked`;
switching to `Linked` with a mismatched pair returns `SymmetryMismatch` until
`mirror_left_to_right()` is called.

## 3. Registry coverage (128 controls, 10 groups)

Counts: Proportions 16, Age 2, Build 9, Breast 18 (9 per side), Glute 30
(15 per side), Hip 8 (4 per side), Calf 4 (2 per side), Hand 14 (7 per side),
Foot 14 (7 per side), **Measurements 13**.

### Proportions — offsets relative to the fitted base, cm unless noted

`proportions.height` −20..20 · `shoulder_width` −14..14 ·
`chest_girth` −25..25 · `waist_girth` −30..30 · `hip_girth` −25..25 ·
`inseam` −12..12 · `arm_length` −10..10 · `torso_length` −6..6 ·
`neck_length` −4..4 · `neck_girth` −6..6 · `head_width` −2..2 ·
`upper_arm_girth` −6..6 · `forearm_girth` −5..5 · `thigh_girth` −12..12 ·
`ankle_girth` −4..4 · `shoulder_balance` (unitless) −1..1.

All default to 0; positive means taller/wider/fuller unless the label says
otherwise (`shoulder_balance` positive raises the left shoulder). Positive
`head_width` widens the head.

### Age

| Name | Unit | Range | Default | Notes |
| --- | --- | --- | --- | --- |
| `age.years` | years | 0..120 | 28 | Existing Soma growth curves (stature, leg ratio) apply outside the adult plateau. Dermal elasticity default follows age. |
| `age.skin_elasticity` | unitless | 0..1 | 0.81 | Dermal override. When not set, it follows `expected_skin_elasticity(age.years)`; it changes phenotype/crease/skin optics, **not** skeletal geometry. |

**Age honesty note:** between ages 18 and 45 the inherited growth curves are a
plateau, so age changes dermal values (elasticity, pore/sheen/scatter in
`SomaUnifiedBodyAdapter`) but not skeletal geometry. Age 8 and 70 do change
stature/leg proportions in the geometry test. No age / soft-tissue ptosis field
was invented without reference data.

### Build — drives the existing phenotype adapter

| Name | Range | Default |
| --- | --- | --- |
| `build.muscle_mass` | 0..1 | 0.45 |
| `build.body_fat` | 0..1 | 0.25 |
| `build.bone_frame` | 0..1 | 0.5 |
| `build.sex_spectrum` | 0..1 | 0.5 |
| `build.shoulder_to_hip_ratio` | 0.75..1.85 | 1.25 |
| `build.ribcage_depth` | 0.65..1.55 | 1.0 |
| `build.abdominal_distension` | 0..1 | 0.0 |
| `build.pelvic_tilt` | −20..25 degrees | 0 |
| `build.posture_arch` | −1..1 | 0 |

`build.sex_spectrum` is explicitly the skeletal/soft-tissue balance continuum
from `AnatomicalPhenotypeParams`, **not gender identity**. `build.pelvic_tilt`
and `build.posture_arch` get analytic fields because the legacy measurement
solver alone had no geometry for them. The others act through the phenotype
adapter's measurements.

### Breast — per side, canonical `breast.{left|right}.<control>`

| Control | Unit | Range | Default |
| --- | --- | --- | --- |
| `size` | % | −30..45 | 0 |
| `projection` | mm | −12..20 | 0 |
| `width` | % | −25..25 | 0 |
| `roundness` | % | −100..100 | 0 |
| `upper` | % | −100..100 | 0 |
| `lower` | % | −100..100 | 0 |
| `lift` | mm | −15..20 | 0 |
| `spacing` | mm | −22..22 | 0 (total span; each side moves half) |
| `gravity` | % | −100..100 | 0 |

These ranges and meanings follow the Humanoit `src/epic/breasts.js` table at
pinned revision `29ef3b4d…` (see §7). The geometry is our own analytic field — see §4.

### Glute — per side, canonical `glute.{left|right}.<control>`

| Control | Unit | Range | Default |
| --- | --- | --- | --- |
| `size` | % | −30..40 | 0 |
| `projection` | mm | −16..25 | 0 |
| `roundness` | % | −100..100 | 0 |
| `spread` | % | −100..100 | 0 |
| `turn` | % | −100..100 | 0 |
| `width` | mm | −14..14 | 0 |
| `high` | mm | −12..12 | 0 |
| `dip` | mm | −12..12 | 0 |
| `upper` | % | −100..100 | 0 |
| `lower` | % | −100..100 | 0 |
| `lift` | mm | −15..18 | 0 |
| `transition` | mm | 0..12 | 0 |
| `adductor` | mm | 0..16 | 0 |
| `fold` | % | −100..100 | 0 |
| `gravity` | % | −100..100 | 0 |

`transition`/`adductor` act on the medial upper thigh below the fold (their own
weight band, **not** multiplied by the rear glute ellipsoid). They move toward
the midline with a per-vertex `|x| − 4 mm` room clamp so no vertex crosses the
midline.

### Hip — per side, canonical `hip.{left|right}.<control>`

`width` mm −15..15 · `depth` mm −15..15 · `shelf` mm −10..10 ·
`taper` mm −10..10

Hip width is the lateral trochanter silhouette (distinct from the paired
`glute.width` outer silhouette); depth is split around the measured hip mid-z
plane. `shelf` targets the iliac crest, `taper` the hip-to-thigh transition.

### Calf — per side

`calf.{left|right}.girth` cm −6..6 · `calf.{left|right}.height` cm −4..4
(belly position along the shin).

### Hand — per side

| Control | Unit | Range | Default |
| --- | --- | --- | --- |
| `length` | cm | −2..2 | 0 |
| `width` | cm | −1.5..1.5 | 0 |
| `thickness` | cm | −1..1 | 0 |
| `finger_length` | cm | −2..2 | 0 |
| `finger_taper` | unitless | −1..1 | 0 |
| `finger_splay` | unitless | −1..1 | 0 |
| `nail_length` | unitless | 0..1 | 0.25 (neutral) |

All hand/foot controls are deltas from their neutral point; e.g. `nail_length
0.25` is neutral, not "25 % length".

### Foot — per side

`length` cm −2..2 · `width` cm −1.5..1.5 · `arch` unitless 0..1 default 0.5 ·
`toe_spread` −1..1 · `toe_length` cm −1.5..1.5 · `heel_width` cm −1..1 ·
`instep` cm −1.5..1.5.

### Measurements — MetaHuman 5.9-shaped offsets (13, added in round 2)

These ids were **appended** after the original 115, so existing names, order and
bounds are untouched. Unit: cm. Default: 0. Range: symmetric ± half of the
captured UE 5.9 range width, rounded up to 0.1 cm (for example Bust Span's
captured 13.681..35.180 → ±10.8). The exact absolute ranges and captured
targets stay on `BODY_MEASUREMENT_SPECS`.

| Canonical control | UE 5.9 constraint name | Offset range cm | Evaluated geometry |
| --- | --- | ---: | --- |
| `measurements.bust_span` | Bust Span | ±10.8 | lateral separation of the two breast apex lines (half per side) |
| `measurements.underbust` | Underbust | ±50.4 | radial scaling of the under-bust rib band |
| `measurements.high_hip` | High Hip | ±48.4 | radial scaling of the iliac-crest band |
| `measurements.knee` | Knee | ±15.2 | radial scaling of the knee band on both legs |
| `measurements.front_interscye_length` | Front Interscye Length | ±13.7 | front upper-chest width between shoulder points (arms excluded) |
| `measurements.upper_arm_length` | Upper Arm Length | ±14.2 | shoulder→elbow axial length |
| `measurements.lower_arm_length` | Lower Arm Length | ±8.4 | elbow→wrist axial length |
| `measurements.elbow` | Elbow | ±15.7 | radial elbow-band girth around the arm axis |
| `measurements.wrist` | Wrist | ±10.3 | radial wrist-band girth around the arm axis |
| `measurements.neck_base` | Neck Base | ±15.7 | radial neck-base-band girth |
| `measurements.neck_to_waist` | Neck to Waist | ±12.8 | vertical torso stretch from the waist line to the neck base |
| `measurements.shoulder_to_apex` | Shoulder to Apex | ±12.3 | raises the breast mound (apex) relative to the shoulder line |
| `measurements.hand_circumference` | Hand Circumference | ±9.8 | radial hand cross-section around the arm axis |

`Rise` and `Shoulder Height` (also in the UE table) are deliberately **not**
editable controls: the UE 5.9 parametric-panel tooltip source
(`SMetaHumanCharacterEditorParametricView.cpp`) marks both “(read only)”. They
exist in the absolute measurement table so `to_measurements` reports them;
`from_measurements` returns `ReadOnlyMeasurement` if a caller tries to change
them. All 27 measurement units are supported by that UI source: every tooltip
says “(cm)”; the three latent axes are unitless and remain `build.*` with a
different scale.

### Absolute measurements and the absolute-vs-offset converter

`BodyMeasurementId` has 27 measurement constraints, exact UE display names via
`ue_name()` (`"Height"`, `"Bust Span"`, `"Front Interscye Length"`, …) and stable
snake keys via `name()` (`height`, `bust_span`, …). `BODY_MEASUREMENT_SPECS`
stores the captured target and both captured ranges (unscaled and
height-scaled). The three latent axes (`Fat`, `Masculine/Feminine`, `Muscularity`)
are not in this set; `build.*` covers them but with a different numeric scale.

- `BodyMeasurementValues::reference(&base)` is the absolute reference profile at
  the default state. Six values come directly from `BodyMeasurements`
  (`Height`, `Chest`, `Waist`, `Hip`, `Inseam`, `Across Shoulder`). The other 21
  scale the captured MC Tina target by `base.height_cm / 168.503` — a documented
  **height-scaled reference estimator** for the converter, not an
  anthropometric measurement claim.
- `state.to_measurements(&base)` returns reference + mapped offsets. It reads
  the existing `proportions.*` offsets for the measurements that map directly
  (Height→height, Chest→chest_girth, Waist→waist_girth, Hip→hip_girth,
  Inseam→inseam, Across Shoulder→shoulder_width, Neck→neck_girth,
  Neck Length→neck_length, Thigh→thigh_girth, Bicep→upper_arm_girth,
  Forearm→forearm_girth), the 13 new `measurements.*` offsets, and the average
  of the paired `calf.left.girth` / `calf.right.girth` for `Calf`. This is a
  **control-space** transform: it does not fold in independent phenotype
  scaling from `age.*` / `build.*`; use `evaluate_body_controls` for the seven
  evaluated `BodyMeasurements` fields.
- `BodyControlState::from_measurements(&base, &targets)` is the inverse. It
  starts from a default (linked) state and sets only measurement-offset
  controls so `to_measurements(base)` reproduces `targets`. It requires all 27
  values (`MissingMeasurement`), rejects non-finite values, translates offset
  range errors to `OutOfRange`, and rejects edits to the two read-only values
  with `ReadOnlyMeasurement`.

The captured absolute min/max are **not** enforced as hard bounds on
`BodyMeasurementValues::set` because they describe one 168.5 cm character's
table (for example its Underbust target 54.23 lies below its own min 60.59).
Offset controls keep their own documented ranges.

## 4. Evaluation path

`evaluate_body_controls` performs, per call:

1. `state.validate()` and base validation (finite vertices, positive finite
   reference measurements).
2. `state.phenotype()` → `AnatomicalPhenotypeParams` (age/build; elasticity
   follows age unless overridden).
3. `SomaUnifiedBodyAdapter::synthesize_body_and_skin` → phenotype measurement
   scaling. The result is normalised against the default phenotype for the same
   reference measurements, then the `proportions.*` deltas are added and clamped.
   This normalisation removes the legacy age curve's 0.1 % adult leg drift so a
   default state is exactly neutral.
4. `PersonaBodySolver::solve_neutral_vertices` applies the global measurement
   scaling (height, chest/waist/hip girths, inseam, shoulder width, arm length,
   shoulder balance). Extremity profiles are zeroed: the new per-side controls
   own all hand/foot deformation.
5. Analytic regional fields on the solved vertices, using anchors from the 24
   landmarks plus data-derived anchors from the rest mesh (front-most chest z,
   rear-most glute z, hip mid-z, limb cross-section centres/radii, hand axis and
   transverse extents, foot bounds).

| Field family | How it evaluates |
| --- | --- |
| `proportions.{height,shoulder_width,chest_girth,waist_girth,hip_girth,inseam,arm_length,shoulder_balance}` | Measurement solver (the same calibrated scaling used by the existing body path). |
| `proportions.{upper_arm,forearm,thigh,ankle,neck}_girth` | Radial scaling of the limb/neck band around its measured cross-section centre, with a tube gate so A-pose arms do not pull legs. |
| `proportions.{torso_length,neck_length,head_width}` | Analytic y-stretch / y-raise / x-scale fields around landmark bands. |
| `build.pelvic_tilt`, `build.posture_arch` | Pelvis-band rotation around the hip pivot; upper-body sagittal bend matching the landmark model's cubic shift. |
| breast | Per-side smooth ellipsoid around a data-derived chest-front anchor. size = radial growth + 0.56 mm/% forward depth, projection = anterior mm, width, upper/lower pole weights, roundness (band-rim depth), lift (y), spacing (half-span outward per side), gravity (down shear + lower-pole transfer). `|x|` fade anchors the sternum. |
| glute | Per-side rear ellipsoid from data-derived posterior anchor. size, projection (posterior), roundness, spread/turn (lateral lobe redistribution), width/high/dip, upper/lower, lift, fold, gravity; transition/adductor use their own medial band. |
| hip | Trochanter y-band for width/depth, crest band for shelf, lower band for taper. |
| calf | Radial band scaling for girth (cm change / local mean circumference radius) and a Gaussian y-shift of the belly centre for height. |
| hand | Arm axis is derived from acromion to the farthest same-side vertex above hip height; hand begins `0.105 × height` before the tip. Length/finger length shift along the axis, width/thickness scale along perpendicular axes, taper narrows toward tips, splay fans width, nail extends the last 3.5 %. |
| foot | Data-derived heel/toe/centre/top box: length/width/toe length/heel width scale, arch/instep lift (height), toe spread. |
| `measurements.*` (13, round 2) | Named measurement offsets: bust span (apex separation), shoulder-to-apex (mound y), underbust/high-hip/neck-base/knee radial bands from mesh-derived cross-sections, front interscye upper-chest x-scale, neck-to-waist torso y-stretch, upper/lower arm length axial fields along the arm frame, elbow/wrist band girths, hand-circumference radial scaling. |

**Neutral contract:** when `BodyControlState::override_count() == 0`, the
evaluator returns the base vertices and reference measurements unchanged
(bit-identical, 0 moved) after validation. Every other state goes through the
same pipeline.

**Side convention:** anatomical left is −X, right is +X; `BodyControlSide::sign`
encodes this. Bilateral fields require `b.x * side.sign() > 0` and use a
midline fade (`smoothstep(0, 0.03, |x|)` for chest; a 4 mm room clamp for the
inner-thigh fields), so no vertex can cross the midline.

**No baked indices:** the fields use landmarks + bounds from the supplied rest
mesh, not vertex indices. The same control state is therefore applicable to the
MHR starter, an imported body mesh or an authored mesh.

## 5. Verified evidence (this checkout, 2026-12-20)

### Unit tests

`cargo test --locked -q -p foreplay-persona` result (lib + integration + doctest,
last run below): 204 library tests (17 in `body_controls::tests`) + 7 + 1 + 2
integration tests + 1 doctest, all passing. Round-1 tests, then five round-2
tests, then the round-10 ladder test:

1. `registry_is_complete_well_formed_and_round_trips_names` — exact 128 count,
   group counts, unique names, min<default<max, exact left/right partners, name
   parse/Display round-trip.
2. `default_state_is_neutral_and_round_trips` — default state returns the probe
   mesh exactly, schema + serde round-trip.
3. `values_are_range_checked_and_round_trip_across_sides` — rejection of
   out-of-range / NaN / infinity without mutation; JSON round-trip; unknown name
   and wrong schema rejected; reset behaviour.
4. `linked_mirrors_and_independent_is_asymmetric` — linked edit mirrors both
   values and mirrors displacements (within 1e-4 m); independent left edit moves
   0 right-side vertices while ≥10 left vertices move; switching back to Linked
   requires matching values (`SymmetryMismatch` otherwise).
5. `every_geometric_control_changes_geometry_at_an_extreme` — **127 / 127**
   geometric controls change the canonical probe mesh by > 1e-5 m (excludes only
   `age.skin_elasticity`, separately asserted to change phenotype elasticity).
   No silent no-op.
6. `proportions_change_measurements_and_geometry` — height +10 cm gives 185.0 cm
   and moves vertices; waist +10 cm gives 90.0 cm; shoulder balance moves.
7. `calibrated_presets_are_reproduced_by_the_continuous_controls` — all 6
   `PersonaBodyPreset`s: `from_preset` state evaluates to the preset's published
   measurements within 0.01 cm on all 7 fields and moves geometry.
8. `breast_projection_is_forward_local_and_keeps_the_midline_still` — +20 mm left
   projection moves only the left breast region forward (max >12 mm), no backward
   displacement, right side and midline untouched, no leak outside the chest band.
9. `glute_projection_is_rearward_side_local_and_does_not_cross_midline`.
10. `hand_and_foot_controls_are_side_local_and_limb_scoped`.
11. `age_and_build_drive_the_phenotype_and_change_the_silhouette`.
12. `original_115_control_ids_are_extended_not_reordered` — index 0 and 114
    unchanged, new ids at 115–127, pinned old bounds, symmetric new offset bounds.
13. `ue59_measurement_table_is_complete_and_exact` — 27 entries with exact UE
    names, captured ranges and targets; read-only set is exactly
    {`rise`, `shoulder_height`}; lookup by UE name is case-sensitive.
14. `absolute_vs_offset_measurement_conversion_round_trips` — the default state's
    `to_measurements` is the reference; editing Underbust/Knee/Calf/Waist/Hand
    Circumference by absolute values produces the expected offsets, the inverse
    reproduces the targets (<1e-3 cm) and the state, and geometry moves.
15. `absolute_measurement_conversion_rejects_read_only_missing_and_bad_values` —
    `ReadOnlyMeasurement`, `OutOfRange`, non-finite, missing and unknown keys.
16. `new_measurement_controls_change_the_expected_region` — all 13 new offsets
    move the probe; bust-span keeps the sternum still; upper-arm length moves
    the arm but not the torso root.
17. `city_crowds_shape_ladder_match_and_control_presets_reproduce_it` — loads the
    local ladder JSON with `include_str!`, checks the six constants match it,
    builds the six presets, asserts measured height/chest/waist/hip/shoulder
    equal the reference (worst abs <0.05 cm; observed 0.0000), ratio error
    <0.005 (observed 0.0000), under<normal<over ordering per sex, and pairwise
    distinctness >5 cm.

### City Sample Crowds body-type shape ladder (round 10)

[`body-controls-city-crowds.md`](body-controls-city-crowds.md) ·
[ladder JSON](city-crowd-body-shape-ladder.json) ·
[comparison JSON](city-crowd-body-shape-ladder-comparison.json).

The six City Sample Crowds `_body` meshes turned out to be **hand-only skin
patches** (10,372/10,648 hand-dominant vertices; remaining lowerarm_twist;
1.108 × 0.187 × 0.163 m male NormalWeight), not a full-body silhouette; their
bounds cannot be used as a stature ladder. The ladder instead uses a reference-only
outer-garment proxy (union `jeans` + `turtleneck` + `loafers`, torso hull
perimeters + skeleton spans). `CITY_CROWDS_SHAPE_PRESETS` gives six presets
(male/female × under/normal/over) built with existing 128-id controls;
`CityCrowdsShapePreset::control_state(&base)` returns the state. All six
reproduce the reference measurement vector exactly (observed max abs error
0.0000 cm, ratio error 0.0000) — **by construction**, not independent silhouette
validation. Missing: true full-body reference, limb silhouette targets, robust
extreme age/muscle, heavier-than-ladder; male overweight already uses waist
+29.83/±30 and hip +24.49/±25. Full caveats and next data needs are in the
round-10 report.

### Real-mesh probe (MHR Full Body Starter GLB, 19,455 vertices)

Run:

```sh
cargo run -p foreplay-persona --example body_controls_probe -- \
  "/Users/xmacbookm5/Projects/persona/Persona-Native-Starter/MHR Full Body Starter.glb" \
  docs/persona/body-controls-mhr-starter-probe.json
```

Reads only the first GLB `POSITION` accessor (no importer, no asset shipped).
Reference measurements: `BodyMeasurements::default()` (175 / 96 / 80 / 96 /
81 / 44 / 61 cm); the mesh bounds are y −0.001..1.726 m, max |x| 0.653 m, so this
is a coarse calibration, not an anthropometric measurement.

Result (round 2, 128 controls / 10 groups): **19,455 vertices; neutral state
moved 0 (max 0.000000 mm); 127 geometric controls evaluated, 0 silent/no-op; min
moved vertices 142; min max-delta 3.339 mm; max max-delta 273.227 mm.** Asymmetry
smoke test (`breast.left.projection = 20 mm`, Independent): left 190 vertices
moved, right 0, max 20.000 mm. Full per-control rows are in
[`body-controls-mhr-starter-probe.json`](body-controls-mhr-starter-probe.json).
The same run also reports `absolute_measurement_count: 27` and
`absolute_offset_roundtrip: true` (default → `to_measurements` →
`from_measurements` equals the default state).

New round-2 controls on the same mesh (value at the tested extreme):

| Control | Value | moved vertices | max Δ mm |
| --- | ---: | ---: | ---: |
| `measurements.underbust` | 50.4 cm | 1,001 | 273.227 |
| `measurements.upper_arm_length` | 14.2 cm | 7,090 | 142.000 |
| `measurements.neck_to_waist` | 12.8 cm | 9,378 | 128.000 |
| `measurements.shoulder_to_apex` | 12.3 cm | 380 | 123.000 |
| `measurements.front_interscye_length` | 13.7 cm | 744 | 114.399 |
| `measurements.high_hip` | 48.4 cm | 265 | 97.887 |
| `measurements.lower_arm_length` | 8.4 cm | 6,184 | 84.000 |
| `measurements.neck_base` | 15.7 cm | 799 | 68.646 |
| `measurements.bust_span` | 10.8 cm | 380 | 54.000 |
| `measurements.elbow` | 15.7 cm | 1,216 | 43.472 |
| `measurements.knee` | 15.2 cm | 438 | 36.827 |
| `measurements.hand_circumference` | 9.8 cm | 5,280 | 20.331 |
| `measurements.wrist` | 10.3 cm | 5,292 | 17.433 |

Selected measured rows (value at the tested extreme):

| Control | Value | moved vertices | max Δ mm |
| --- | ---: | ---: | ---: |
| `proportions.height` | 20 cm | 15,062 | 197.283 |
| `proportions.inseam` | 12 cm | 4,393 | 119.973 |
| `age.years` | 120 yr | 19,455 | 69.066 |
| `build.shoulder_to_hip_ratio` | 1.85 | 14,778 | 105.600 |
| `build.body_fat` | 1.0 | 19,455 | 50.916 |
| `breast.left.projection` | 20 mm | 380 | 20.000 |
| `breast.left.size` | 45 % | 380 | 33.387 |
| `breast.left.gravity` | 100 % | 380 | 14.317 |
| `glute.left.projection` | 25 mm | 444 | 25.000 |
| `glute.left.adductor` | 16 mm | 236 | 11.669 |
| `glute.left.width` | 14 mm | 236 | 14.000 |
| `hip.left.width` | 15 mm | 9,220 | 15.000 |
| `calf.left.girth` | 6 cm | 794 | 14.100 |
| `calf.left.height` | 4 cm | 1,078 | 40.000 |
| `hand.left.length` | 2 cm | 5,200 | 20.000 |
| `hand.left.finger_length` | 2 cm | 3,198 | 20.000 |
| `foot.left.length` | 2 cm | 2,376 | 20.000 |
| `foot.left.arch` | 1.0 | 2,378 | 10.000 |

This is evidence of **nonzero deterministic geometric response**, not evidence
of anatomical accuracy or silhouette parity with a commercial body authoring
system. No silhouette comparison board exists yet.

## 6. UE 5.9 MetaHuman parametric body constraint evidence

Because UE 5.9 exists locally, the live MetaHuman parametric body table was
read headlessly with a read-only Python probe
([`scripts/ue_persona_body_constraints_probe.py`](../../scripts/ue_persona_body_constraints_probe.py)).
The run used
`UnrealEditor-Cmd /tmp/mc_tina_ue/mc_tina.uproject -run=pythonscript -script=… -nullrhi -unattended -nosplash -nosound -nosave` (engine `5.9.0-61469031+++UE5+Release-5.9`)
on `/Game/Tina/MC_Tina.MC_Tina`, calling
`MetaHumanCharacterEditorSubsystem.get_body_constraints(character, False/True)`.
It wrote 30 constraints × 2 (unscaled and height-scaled ranges) = 60 rows to
[`body-controls-ue59-constraints.json`](body-controls-ue59-constraints.json).
Every returned constraint had `is_active = false`; some targets lie outside the
reported min/max (for example Chest target 72.6 with min 73.29 unscaled), so
treat these as the model's editable table, not as a verified valid range.

Unscaled table (cm except the last three):

```
Height 131.93..214.99 (target 168.50)   Chest 73.29..156.36     Bust Span 13.68..35.18
Underbust 60.59..161.24   Waist 53.75..156.36   Rise 56.68..136.81   Inseam 46.91..107.50
Hip 74.27..161.24   High Hip 64.50..161.24   Neck Base 32.25..63.52   Neck 30.29..54.72
Thigh 38.11..102.61   Knee 25.41..55.70   Calf 25.41..58.63
Front Interscye Length 26.39..53.75   Upper Arm Length 24.43..52.77
Lower Arm Length 17.59..34.20   Bicep 19.54..61.57   Elbow 15.64..46.91   Wrist 10.75..31.27
Neck to Waist 26.39..51.79   Across Shoulder 21.50..52.77
Shoulder Height 109.45..187.63   Shoulder to Apex 18.57..43.00
Neck Length 3.91..17.59   Forearm 13.68..48.86   Hand Circumference 11.73..31.27
Fat −2.75..2.75   Masculine/Feminine −2.00..2.00   Muscularity −2.32..2.32
```

With `bScaleMeasurementRangesWithHeight=true` many ranges narrow (for example
Calf 28.85..48.79, Thigh 43.28..78.00, Waist 60.20..137.21); height-based scaling
was therefore a real API behaviour, not noise.

Units / read-only evidence: the same engine plug-in's
`MetaHumanCharacterEditor/Private/UI/Widgets/SMetaHumanCharacterEditorParametricView.cpp`
tooltips say “(cm)” for every measurement constraint and “(read only)” for
`Rise` and `Shoulder Height` (all three latent axes are unitless). The
constraint struct itself carries no unit field, so this is the source for the
units recorded above.

What this tells us:

- The exposed MetaHuman parametric body is a **27-measurement constraint table
  plus three latent axes** (`Fat`, `Masculine/Feminine`, `Muscularity`).
  It has no direct control named breast volume/projection/roundness, glute
  projection/roundness/spread, hip shelf, calf belly height, finger taper/splay
  or foot arch. Our registry covers those regions with our own analytic controls.
  This does not prove MetaHuman cannot make those shapes elsewhere (its sculpt
  tooling is not inspected here); it does prove these are not in this parametric
  constraint API.
- Our `proportions.*` fields are **offsets in cm relative to the fitted base**;
  MetaHuman constraints are **absolute measurements in cm with a
  height-dependent range**. Round 2 adds the 13 missing measurement offsets and
  the 27-value absolute converter above instead of re-labelling offsets as
  absolutes.
- Our `build.*` [0, 1] axes are not the same units as MetaHuman's −2.75..2.75 Fat,
  −2..2 Masculine/Feminine and −2.32..2.32 Muscularity.

Round-2 coverage of the 27 UE 5.9 measurement constraints: 12 map to an existing
offset control (Height, Chest, Waist, Inseam, Hip, Neck, Neck Length, Thigh,
Calf, Bicep → upper_arm_girth, Forearm → forearm_girth, Across Shoulder →
shoulder_width) and 13 map to the new `measurements.*` controls. The remaining
two (`Rise`, `Shoulder Height`) are read-only by the UE UI evidence and are
reported through `BodyMeasurementValues` but have no editable control. The three
latent axes are represented by `build.*` with a different scale; no
unit-conversion formula between [0,1] and the UE axis range is claimed.

## 7. Blockers, what is imported, and what reference data is needed

| Gap | Exact blocker / what is missing | Next action |
| --- | --- | --- |
| Humanoit 29 MHR body controls (`src/body/parameters.js`) | The upstream control algebra expands through MHR identity and bone-length parameter arrays (`Frame`, `Fullness`, `Muscle`, torso/leg/arm/head controls, height 145–210, rest −100..100). Our MHR starter GLB has 117 morph channels but only generic names `Body - MHR body 01..20`, `Body - MHR hand 01..05`, no semantic basis. The mapping control → MHR identity array indices and skeleton anchors is not available in our data. | At minimum reuse our canonical controls (they overlap semantically). Full import needs the MHR identity array mapping + named shape bases: obtain the MHR v1.2.2 identity model / parameter transform or fit axes from paired reference meshes (per control sweep, with held-out error). |
| Humanoit 40 proportions (32 primary + 8 foot) | The upstream `proportionField` warps around joint anchors (`upperarm_l`, `lowerarm_l`, `hand_l`, `thigh_l`, `calf_l`, `foot_l`), and needs the 73,639-vertex base index space for its masks. Our MHR starter is 19,455 GLB vertices / 36,874 triangles / 126 joints; its joint ids exist in the local asset but there is no checked-in neutral-body joint/anchor table. Not all upstream semantics are represented (shoulderY/pelvisY/kneeY shifts, ribZ/waistZ/seatZ shifts, head/neck etc. are only partly covered: our equivalents are height, head_width, neck_*, torso_length, shoulder_balance). | Build a checked-in (license-cleared) joint-anchor + topology table for the owned MHR starter; port the named proportion controls on top of our field helpers one family at a time; add held-out landmark error tests. |
| Local contour curves (`torso 18 stations × outer/front/back`, `leg 16 × 4`, `arm 11 × 3`, back/shoulder + joint placement) | Per-station vertex masks depend on the upstream topology; no station mapping for our mesh. | After the anchor table exists, derive section masks from the landmark/height bands; otherwise keep as explicit Unsupported. |
| Soft-body physics (breast firmness/damping/support; glute share) | [Regional secondary motion](secondary-motion.md) adds a separate opt-in profile to the pinned source. It applies after static shape and skinning in Foreplay Player. | Compare a contact-capable tetrahedral cage against matched MHR motion and Houdini reference captures. |
| Explicit anatomical detail (nipple/areola/gland, genital) | Not in the Humanoit source/assets and not part of this shape-slice; needs separate licensed clean-room authoring. | Separate optional layer, default off; do not hide behind generic breast sliders. |
| Skin/age/dermal geometry | `age.skin_elasticity` drives phenotype and the skin adapter only; our evaluator does not feed it into vertex geometry. Age 18–45 only changes dermis. | Add age-specific soft-tissue fields only after reference evidence; skin/eye material parity belongs to the other workstreams. |
| SuperPersona program/command integration | Not wired in this slice (avoided agent-1's `program.rs`/`character.rs`). No `SuperPersonaCommand::SetBodyControl` exists yet; no Studio body tab. | Add one revisioned command family and a registry-driven Studio section (sliders from `BODY_CONTROL_SPECS`, unit label, linked toggle). |
| UE absolute-measurement calibration | Round 2 adds the 27 names, units, captured ranges and an absolute↔offset converter, but the geometry fields are analytic and **not calibrated against UE body responses**. The reference profile for 21/27 measures is a height-scaled MC Tina target estimator, not a per-body measurement. | Use the UE probe to dump constraint tables for several bodies (male/female/heavy/lean/short/tall/old/young); set `SetBodyConstraints`, export body DNA / read evaluated vertices; fit our fields to the delta responses; store held-out error. |
| Latent-axis unit conversion | `build.muscle_mass/body_fat/sex_spectrum` are [0,1] phenotype values from `AnatomicalPhenotypeParams`; UE's `Muscularity` / `Fat` / `Masculine/Feminine` are −2.32..2.32 / −2.75..2.75 / −2..2 and were not calibrated to those axes. | Calibrate with sampled UE targets before claiming a converter for the 3 axes. They remain outside `BodyMeasurementValues`. |
| Read-only UE constraints | `Rise` and `Shoulder Height` are read-only in the UE 5.9 parametric panel (tooltip evidence); they have no editable offset control here. | Record them in reports (done) / derive them from geometry if a future authoring surface needs them. |
| `proportions.shoulder_width` range | Widened to ±14 cm so every calibrated preset round-trips (MaleAthleticMuscular needed −11.34 cm after phenotype synthesis). This is wider than upstream's ±22..18 % shoulder span. | Revisit when the preset bridge is calibrated against absolute measurements instead of deltas. |

Reference diversity still needed (the user's list, narrowed to what blocks body
control parity): **body** — male/female, heavier/leaner, short/tall, older/younger
with usable body DNA (DCC exports where possible) plus same-camera boards;
**skin/tone** — several tones with surface detail; **wardrobe** — fitted top,
bottom and full outfit per body shape for clearance tests. Hair/groom parity is
out of this file's scope.

## 8. Next steps (ordered)

1. `BodyControlState` is now persisted by the Super Persona program commands and
   carried as an optional validated `CharacterDocument` field through
   `publish_body_controls` (see
   [character-document-body-controls.md](character-document-body-controls.md)).
   Remaining: unify the project-level and document-level snapshots and wire the
   state into the Studio body tab / Player skinned geometry.
2. Calibrate the 13 round-2 measurement fields against UE-sampled responses;
   add the latent-axis (Fat / Masculine-Feminine / Muscularity) conversions only
   after such calibration. The absolute↔offset converter and 27-entry table are
   now in place (`BodyMeasurementValues`, `to_measurements` /
   `from_measurements`).
3. Calibrate field coefficients against UE-sampled body responses (multiple body
   types), with held-out landmark / silhouette error and garment-clearance checks.
4. Port the Humanoit 40 proportions / contours once the owned MHR joint anchors are
   available; mark them Unsupported until then.
5. Static soft-tissue physics and anatomical detail layer remain separate.
   Do not describe current static controls as MetaHuman parity.

## 9. Provenance / licensing

- Breast, glute and approximate proportion ranges/labels were read from Humanoit
  source at pin `29ef3b4d429ff6211194d36fe369158e784d0e1c`
  (`src/epic/proportions.js`, `src/epic/breasts.js`, `src/epic/glutes.js`,
  `src/epic/foot-profile.js`, `src/body/parameters.js`) as **facts for
  compatibility**. The Rust displacement fields are our own implementation
  (not copied code). Humanoit code is MIT per its licence file; any later code
  reuse must carry the notice.
- MHR v1.2.2 is Apache-2.0; the local starter GLB is only read by the probe and is
  not checked in. Keep the MHR LICENSE/NOTICE with any shipped body asset.
- The UE 5.9 constraint table and MC Tina were read locally for reference only;
  no Epic asset bytes are stored or shipped. MetaHuman is named only as a factual
  reference in this research document. Unit and read-only facts come from the
  installed 5.9 editor source
  `MetaHumanCharacterEditor/Private/UI/Widgets/SMetaHumanCharacterEditorParametricView.cpp`
  (tooltip strings), cross-checked with the 60-row probe JSON.
