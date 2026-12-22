# ANSUR II external validation probe — six-preset families + macro output

**Executed:** 2026-12-21 CST · **Owner:** `anatomy-research`
**Addresses:** A3 gap (independent anthropometric validation instead of by-construction checks)
**Follows:** [anatomy-research.md](anatomy-research.md) §A3+A4 · [body-controls-city-crowds.md](../body-controls-city-crowds.md)

> **Status: first external calibration pass; NOT an A3 gate pass.** The repo has
> two six-preset families: `PersonaBodyPreset` (six calibrated
> reference-character presets) and the City Crowds
> `CITY_CROWDS_SHAPE_PRESETS` measured outfit-shell ladder. The probe
> validates the public ANSUR II data path and tests both on a held-out split.
> Neither family reaches A3's ≤3 % median / ≤6 % P90 target; the Persona set
> at least uses closer definitions (biacromial shoulder width,
> acromion-to-wrist arm), but its girths are still model measurement targets.
> City Crowds girths are outfit-shell convex hulls (clothing ease); its
> shoulder joint span has no ANSUR equivalent. So this is an honest external
> baseline and a prioritisation signal, not a falsification of MHR.

**Artifacts**

- Probe: [`scripts/probe_persona_ansur2_validation.py`](../../../scripts/probe_persona_ansur2_validation.py)
- Aggregate receipt: [ansur-ii-validation.json](ansur-ii-validation.json) (66 KB; aggregate numbers only)
- Pin test: [`crates/foreplay-persona/tests/ansur_ii_validation_probe.rs`](../../../crates/foreplay-persona/tests/ansur_ii_validation_probe.rs)
  (4 tests: dataset/split/summary; City Crowds errors/baseline/coverage; definition flags + macro envelope; PersonaBodyPreset comparisons + Rust-const mirror)
- This report

No runtime code changed. No ANSUR CSV rows are committed; raw files stayed in
`/tmp/ansur2/` and the JSON has aggregates only. No official MHR arrays were
committed (the optional macro envelope reads them from local paths).

---

**Round-17 follow-up:** [ansur-ii-landmark-operator.md](ansur-ii-landmark-operator.md) implements the bounded ANSUR-height surface-loop operator on MHR skin and reassesses the six MHR-fitted City Crowds presets (11/18 cells improve; mean median 12.78 → 13.64 cm; hull↔surface only 0.16 cm).

---

## 1. Data and split

**ANSUR II public data** (Penn State OPEN Design Lab; 4,082 male + 1,986 female
adult US Army personnel, ages 17–58; 93 measures):

- Landing page: <https://www.openlab.psu.edu/datasets/ansur2/>
- Male CSV: <https://tools.openlab.psu.edu/publicData/ANSUR_II_MALE_Public.csv>
  — 2,000,794 bytes, SHA-256 `0547aea0170e5293de519389981135e75803f02e6d40c77ace740decc0caac64`
- Female CSV: <https://tools.openlab.psu.edu/publicData/ANSUR_II_FEMALE_Public.csv>
  — 976,573 bytes, SHA-256 `ed7e800aa97a4d42f8286b988be2fe1883a2e789588169db959864b707d1757a`
- Methods report: Gordon et al. 2015, *2012 Anthropometric Survey of U.S. Army
  Personnel: Methods and Summary Statistics*, NATICK/TR-15/007 —
  <https://tools.openlab.psu.edu/publicData/ANSURII-TR15-007.pdf>
- Units: linear measures mm (script converts `/10` to cm); the column named
  `weightkg` is actually hectograms (OpenLab note; script converts `/10` to kg
  for BMI only).
- Licensing note: the report is marked approved for public release,
  distribution unlimited; the dataset landing page has no explicit licence
  statement. Raw rows are therefore **not redistributed** — only aggregates.
- Sample caveat: US Army/military (incl. reservists), not a civilian
  representative sample; mostly BMI ≥ 25 (held-out: 73.7 % male, 52.7 % female).
  Use for shape ordering/ranges only.

The script hash-checks both CSVs and fails on mismatch.

### Deterministic train / held-out split

`heldout = sha256("foreplay-ansur2-r16|" + sex + "|" + subjectid)[0] % 5 == 0`
(≈20 %). All error numbers below are on the **held-out** split; percentile
references and the regression baseline are fit on the **train** split.

| sex | total | held out | train |
| --- | ---: | ---: | ---: |
| Male | 4,082 | 825 | 3,257 |
| Female | 1,986 | 372 | 1,614 |

Train medians (p50) and p5–p95: male stature 175.5 (164.4–187.0), chest 105.6
(92.2–120.7), waist 93.5 (76.8–113.4), hip 101.7 (89.8–115.1); female stature
162.6 (152.5–174.0), chest 94.0 (82.4–109.3), waist 85.3 (70.9–104.2), hip
102.1 (90.1–115.6). `hip` is compared to ANSUR `buttockcircumference`; see
definitions.

---

## 2. `PersonaBodyPreset` — six calibrated reference-character presets

These are the six presets in
`crates/foreplay-persona/src/body_mhr.rs` (`PersonaBodyPreset::measurements()`):
FemalePetiteSlender, FemaleAthleticToned, FemaleCurvyHeavy, MaleLeanSlender,
MaleAthleticMuscular, MaleBroadHeavy. The probe mirrors their documented cm
measurements (source: `persona_body_preset_source` in the JSON). Their
definitions are closer to ANSUR than the City Crowds shell:
`shoulder_width_cm` is documented "Biacromial shoulder width" and is compared
to ANSUR `biacromialbreadth`; `arm_length_cm` is "Acromion-to-wrist arm length"
and is compared to the sum `acromionradialelength + radialestylionlength`;
`inseam_cm` is compared to ANSUR `crotchheight`. These remain model
measurement targets, not a caliper on the same body.

Again: same-sex held-out subjects ±2.5 cm of preset stature. **Cells are
median / P90 absolute error in cm.**

| preset | n | stature | chest | waist | hips | shoulder (biacromial) | arm (acromion→wrist) | inseam (crotchheight) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| female_petite_slender | 88 | 1.35 / 2.20 | 13.25 / 24.23 | 24.85 / 36.26 | 14.25 / 23.36 | 0.85 / 2.60 | 1.25 / 3.23 | 2.50 / 5.93 |
| female_athletic_toned | 61 | 1.10 / 2.00 | 7.00 / 17.80 | 17.70 / 38.70 | 7.40 / 20.00 | 3.50 / 5.60 | 1.90 / 3.70 | 2.90 / 5.30 |
| female_curvy_heavy | 28 | 1.00 / 2.20 | 12.50 / 17.72 | 7.95 / 15.74 | 11.50 / 18.77 | 4.95 / 7.23 | 1.60 / 3.46 | 5.95 / 8.56 |
| male_lean_slender | 244 | 1.40 / 2.30 | 14.70 / 26.77 | 20.45 / 33.80 | 12.10 / 20.60 | 1.25 / 3.07 | 1.80 / 3.70 | 2.55 / 5.70 |
| male_athletic_muscular | 95 | 1.20 / 2.10 | 6.30 / 15.00 | 13.70 / 27.22 | 5.80 / 15.28 | 8.00 / 9.90 | 2.30 / 4.70 | 3.60 / 7.00 |
| male_broad_heavy | 27 | 1.40 / 2.14 | 16.30 / 26.82 | 11.20 / 23.70 | 7.80 / 19.48 | 9.90 / 11.26 | 2.60 / 4.70 | 6.80 / 9.76 |

Across the six: median absolute error ranges are stature 1.0–1.4 cm, chest
6.3–16.3, waist 7.95–24.85, hips 5.8–14.25, shoulder 0.85–9.9, arm 1.25–2.6,
inseam 2.5–6.8 cm. Median relative error ranges: chest 5.76–15.13 %, waist
9.05–29.29 %, hips 5.54–14.21 %, arm 2.31–3.85 %. **Even the "calibrated"
Persona presets are not ANSUR-calibrated**: the closest definitions (arm
acromion→wrist) are closest to the A3 band, while chest/waist/hips still miss
badly. Shoulder width shows the same non-calibration in another form: the
athletic/curvy/broad presets sit at the 99–100th ANSUR biacromial percentile
(shoulder median error 8–9.9 cm for male athletic/broad; female athletic 3.5 cm);
the smaller presets are near the 38–70th percentile. n is small for
`female_curvy_heavy` (28) and `male_broad_heavy` (27); those rows are weaker.

## 3. City Crowds measured ladder — six outfit-shell reference presets

Preset vectors come from the committed
[city-crowd-body-shape-ladder.json](../city-crowd-body-shape-ladder.json)
(the same measured values are reproduced exactly by
`CITY_CROWDS_SHAPE_PRESETS`; the script checks the comparison JSON's
`measured.*`). For each preset we select same-sex held-out subjects **within
±2.5 cm of its stature** and compute median / P90 of absolute error over those
subjects. ("Error" = presets' measured value − actual ANSUR value; absolute.)

### Chest / waist / hip — median |error| / P90 |error| in cm (median relative %)

| preset | n | chest | waist | hip |
| --- | ---: | ---: | ---: | ---: |
| male_under | 234 | **6.05 / 15.58** (5.8 %) | **8.86 / 19.88** (9.6 %) | **5.75 / 13.11** (5.9 %) |
| male_normal | 234 | **8.35 / 17.95** (7.5 %) | **7.90 / 16.02** (8.5 %) | **4.94 / 11.59** (5.0 %) |
| male_over | 241 | **15.45 / 26.15** (14.7 %) | **29.36 / 43.66** (31.3 %) | **31.82 / 40.62** (31.5 %) |
| female_under | 115 | **7.03 / 18.71** (7.6 %) | **15.37 / 29.13** (18.1 %) | **13.54 / 23.04** (13.4 %) |
| female_normal | 115 | **5.44 / 12.46** (6.0 %) | **7.99 / 21.65** (9.7 %) | **5.65 / 14.75** (5.8 %) |
| female_over | 116 | **15.45 / 23.90** (16.7 %) | **18.48 / 28.18** (21.8 %) | **22.65 / 29.55** (22.5 %) |

P90 relative errors reach **54.9 %** (male_over waist) and **44.1 %**
(male_over hip); the best median relative error across all six×three
comparisons is 5.0 % (male_normal hip). Across the six presets the median
absolute-error ranges are 5.44–15.45 cm chest, 7.90–29.36 cm waist,
4.94–31.82 cm hip, with P90 ranges 12.46–26.15 / 16.02–43.66 / 11.59–40.62 cm.
(Relative error = |preset − actual| ÷ actual × 100.) The A3 target
(median ≤3 %, P90 ≤6 %) is not close under these raw definitions.

### Percentile position of the measured preset value (train, sex-specific)

| preset | chest pct | waist pct | hip pct |
| --- | ---: | ---: | ---: |
| male_under | 32.4 | 28.9 | 26.2 |
| male_normal | **78.9** | 46.9 | 57.0 |
| male_over | 95.1 | **99.2** | **100.0** |
| female_under | 13.1 | **2.9** | **1.5** |
| female_normal | 55.1 | **17.7** | **18.5** |
| female_over | 93.2 | 93.9 | **99.4** |

This is the clearest new finding: the City Crowds **labels are not ANSUR
percentile labels**. `male_normal` has an ANSUR-78.9th-percentile chest but a
46.9th-percentile waist; `female_normal` sits at the 17.7th waist / 18.5th
hip percentiles. `male_over` is effectively at the 100th percentile of hip
and 99.2th of waist, while `female_under` is at 2.9th waist / 1.5th hip. These
are the local City Crowds file labels (not BMI; prior report says so) and have
no external calibration.

### External baseline: sex-specific height-only OLS (train → held-out)

`target_cm = a + b * stature_cm`, per sex and per measure. Held-out errors:

| sex | target | median | P90 | median rel | P90 rel |
| --- | --- | ---: | ---: | ---: | ---: |
| Male | chest | 6.05 cm | 14.08 cm | 5.86 % | 13.26 % |
| Male | waist | 7.95 cm | 17.65 cm | 8.50 % | 18.82 % |
| Male | hip | 4.88 cm | 12.14 cm | 4.76 % | 11.81 % |
| Female | chest | 5.16 cm | 12.85 cm | 5.64 % | 13.81 % |
| Female | waist | 6.91 cm | 15.81 cm | 8.09 % | 18.11 % |
| Female | hip | 4.69 cm | 11.53 cm | 4.64 % | 11.35 % |

The six presets offer **no demonstrated advantage over a trivial
sex + height OLS line**: the `normal`/`under` preset bands are in the same
median-error range and the `over` bands are much worse. This baseline is the
minimum any calibrated body model should beat.

### Coverage of the six-preset set (held-out)

- Same-sex preset girth envelope (chest/waist/hip all inside the 3-tier min–max):
  **57.1 % male, 80.4 % female**.
- Stature inside the preset height span: **4.4 % male, 1.9 % female** — the six
  presets are fixed near 174.1–174.7 cm (male) and 163.0–163.3 cm (female), so
  most adults are outside their height. (Chest-only / waist-only / hip-only
  coverages: male 63.9 / 72.5 / 73.6 %, female 82.8 / 92.5 / 97.3 %.)
- Nearest-preset RMS standardized distance over (stature, chest, waist, hip),
  using train mean/SD: male median 0.675 / P90 1.181 (78.8 % ≤1 SD); female
  median 0.822 / P90 1.285 (66.9 % ≤1 SD). Nearest assignments: male
  under 385 / normal 401 / over 39; female under 42 / normal 256 / over 74.
  The set spans the centre but is a very coarse quantization.
- BMI context (not a preset label): train median 27.45 male / 25.27 female;
  held-out BMI ≥25 fraction 73.7 % male / 52.7 % female.

---

## 4. Definition mismatches — the numbers above are not like-for-like

The table below is for the City Crowds measured ladder (§3); its operator is
documented in [body-controls-city-crowds.md](../body-controls-city-crowds.md):
outfit-shell **convex-hull** perimeters at fixed joint-derived slices and
skeleton joint spans. ANSUR is skin **tape/beam caliper** at anatomical
landmarks. (§2's PersonaBodyPreset family uses closer
`BodyMeasurements` fields — biacromial shoulder width, acromion-to-wrist arm
length, crotch-height inseam — but those are still model targets, not the
ANSUR caliper on the same person.) ANSUR definitions were read from the
NATICK/TR-15/007 report.

| our measure | ours (preset measurement) | ANSUR column / definition | status |
| --- | --- | --- | --- |
| stature | `head_joint_y + 0.115 m` (City Crowds convention; macro operator uses mesh y extent) | `stature`: anthropometer to top of head, Frankfurt plane, feet together | **proxy** |
| chest | convex hull of outfit shell at `spine_05.y − 0.02`, arm triangles removed | `chestcircumference`: tape at chest point, anterior (fullest chest; nipple for males) | **not like-for-like** — clothing ease + slice + hull vs tape |
| waist | convex hull of outfit shell at `spine_03.y + 0.05` | `waistcircumference`: tape at the **omphalion (navel)**, not natural waist | **not like-for-like** — landmark not verified |
| hip | convex hull of outfit shell at `pelvis.y + 0.02` | `buttockcircumference`: tape at buttock point posterior/lateral (greatest prominence) | **not like-for-like** |
| shoulder joint span | `upperarm_l` ↔ `upperarm_r` joint-origin distance | no equivalent. `biacromialbreadth` = acromion-tip ↔ acromion-tip (seated, beam caliper); `bideltoidbreadth` = outer deltoid ↔ outer deltoid | **no ANSUR equivalent** — descriptive only |
| upper arm length | shoulder joint ↔ elbow joint (centers) | `acromionradialelength` = acromion → radiale (elbow), beam caliper parallel to arm; `shoulderelbowlength` = acromion → olecranon bottom (elbow flexed 90°) | **no direct equivalent** — proxy only |
| lower arm length | elbow joint ↔ wrist joint | `radialestylionlength` = radiale → stylion | **closest analogue, proxy only** |

Quantitative warning signs from the held-out band (ratios = preset value ÷
ANSUR band median, range over six presets):

- shoulder joint span is **0.755–0.967× biacromial** and **0.615–0.788×
  bideltoid**; its train percentile is 0.0–21.6 against biacromial (and
  0.0–1.4 against bideltoid). A joint-center span *should* be smaller than
  acromion-tip/outer-deltoid breadths; this is a definition gap, **not** a
  model error, and it is excluded from the error claims.
- upper arm joint length is **0.777–0.881× acromion-radiale** (train percentile
  0.0–0.62); the acromion landmark / surface segment is longer than the
  joint-center chain. Exclude too.
- lower arm is **1.013–1.039× radiale-stylion** (train percentile 58.9–72.0) —
  the closest numeric analogue, but still joint centers vs surface landmark.
- even the "core" chest/waist/hip rows mix clothing ease, convex hull vs tape
  and unverified slice heights. Treat their errors as an **upper-bound-ish
  discrepancy of incomparable definitions**, not as a measurement-operator
  validation.

No shoulder/upper/lower-arm value is used in the "A3 gate not passed" wording;
only the chest/waist/hip rows (still definition-mismatched) are used and are
clearly labelled.

### ANSUR definition sources (checked in the report)

- (24) CHEST CIRCUMFERENCE: "maximum horizontal circumference of the chest at
  the level of chest point, anterior … maximum point of quiet respiration."
- (87) WAIST CIRCUMFERENCE (OMPHALION): "horizontal circumference of the
  waist, passing over all omphalion landmarks is measured with a tape."
- (16) BUTTOCK CIRCUMFERENCE: "horizontal circumference of the trunk at the
  level of the buttock point, posterior, right and left lateral landmarks …".
- (8) BIACROMIAL BREADTH: distance between right and left acromion landmarks,
  beam caliper, seated.
- (11) BIDELTOID BREADTH: maximum horizontal distance between lateral margins
  of the upper arms on the deltoid muscles.
- (3) ACROMION-RADIALE LENGTH: acromion → radiale, beam caliper parallel to
  the arm; (69) SHOULDER-ELBOW LENGTH: acromion → olecranon bottom, elbow
  flexed 90°; (67) RADIALE-STYLION LENGTH: radiale → stylion.
- (75) STATURE: vertical standing surface to top of head, anthropometer,
  Frankfurt plane.

---

## 5. A2 Humanoit macro output — context only

The committed [humanoit-macro-probe.json](humanoit-macro-probe.json) default
measurement vector (Humanoit defaults: `height=173`, others 0 →
`identity[0] = −0.1`, **not** zero identity) is
`[172.681, 104.851, 91.211, 105.985, 35.172, 25.68, 27.0]` cm. Its
train-split ANSUR percentile:

| measure (our value) | male pct | female pct |
| --- | ---: | ---: |
| stature 172.681 | 34.1 | 92.8 |
| chest 104.851 | 47.3 | 88.5 |
| waist 91.211 | 42.6 | 71.2 |
| hip 105.985 | 71.1 | 70.3 |
| shoulder joint span 35.172 | 0.06 biacromial / 0.0 bideltoid | 21.6 biacromial / 0.0 bideltoid |
| upper arm 25.68 | 0.0 acromion-radiale / 0.0 shoulder-elbow | 0.19 / 0.0 |
| lower arm 27.0 | 56.6 radiale-stylion | 95.8 |

The default is not sex-labelled (34.1st-percentile male / 92.8th-percentile
female stature) and was never calibrated. The shoulder/upper-arm percentile ~0 is
the same definition gap as above, not a finding that MHR arms are wrong.
Macro default has **no** claimed validated anthropometric fit.

**69-fixture macro envelope (reachability only).** Using the same evaluator
and measurement operator as the macro probe, the committed 69 macro fixture
states (default, all_min, all_max, 29 single-control extremes, 8 random) span:
stature 152.535–192.887, chest 76.639–136.534, waist 52.625–128.112, hip
72.600–137.647 cm. Against held-out ANSUR:

- all-four-core-metric combined coverage: **98.9 % male, 94.1 % female**
  (this is a reach envelope, not a distribution);
- all core P5–P95 intervals are inside the envelope except **female held-out
  stature P5 = 152.055 < envelope min 152.535** (by 0.48 cm);
- these 69 states are a design fixture, not a random population sample, and
  the all_min/all_max states are extreme (e.g. waist 52.6 / 128.1).
So the macro layer's reach spans the ANSUR range, but this says nothing about
whether a random macro state has realistic probabilities; no density or
percentile calibration exists yet.

To regenerate the envelope section, rerun the same script with local official
MHR files:

```sh
PYTHONDONTWRITEBYTECODE=1 /opt/homebrew/bin/python3.13 \
  scripts/probe_persona_ansur2_validation.py \
  --ansur-dir /tmp/ansur2 \
  --mhr-rig /tmp/mhr-common/rig.npz \
  --mhr-lod1 /tmp/mhr-lod1/lod1.npz
```

(Without `--mhr-rig`/`--mhr-lod1` the JSON still has every ANSUR-only section;
the optional macro envelope is simply omitted.)

---

## 6. What this does and does not establish

**Does**

- Establishes a reproducible, hash-checked ANSUR II external baseline with a
  deterministic 80/20 held-out split and aggregate-only receipt.
- Quantifies that **both** six-preset families are **not** ANSUR-calibrated.
  `PersonaBodyPreset` chest/waist/hip median absolute errors are 6.3–16.3 /
  7.95–24.85 / 5.8–14.25 cm (median relative 5.8–15.1 / 9.0–29.3 / 5.5–14.2 %);
  its closest-definition arm length is 1.25–2.6 cm median (2.3–3.9 %), but
  athletic/curvy/broad shoulders sit at the 99–100th biacromial percentile.
  City Crowds ladder percentile positions are also uneven (female_normal
  waist 17.7 %, male_normal chest 78.9 %, male_over hip 100 %), and their
  held-out same-height errors are roughly a sex+height OLS line or worse.
  Neither family should be presented as ANSUR-validated tiers.
- Documents exactly where the measurement definitions diverge (shoulder joint
  span has no ANSUR equivalent; chest/waist/hip are outfit convex hulls at
  slice heights vs skin tape at named landmarks; height is a City Crowds
  convention).

**Does not**

- It does not pass the A3 gate (held-out median ≤3 % / P90 ≤6 % / stature
  ≤1 cm, plus all latents in range). The raw preset comparison misses it by a
  wide margin.
- It is not yet a fair test of the MHR body model: a landmark-matched
  measurement operator (ideal: slice at the subject's omphalion/chest height,
  skin mesh without outfit, surface tape rather than convex hull) and the
  planned 40-subject identity+skeleton fit with 8 held-out measures were not
  done. The current "core" errors conflate definition mismatch with shape
  error.
- It makes no claim about civilians, children, age/ethnicity subgroups, or
  universal body proportions (ANSUR is adult US military, mostly BMI ≥25).
- The ±2.5 cm stature band is a heuristic chosen for this probe, not a
  pre-registered protocol.

**Next step (if A3 is to be closed):** implement an ANSUR-landmark-matched
operator on the MHR skin mesh (omphalion / chest point anterior / buttock
prominence, surface girth or geodesic loop, no garment hull), then run a
held-out calibration of identity-20 + relevant skeleton scales on 6 inputs and
score the 8 held-out measures from the A3 plan. Do not re-fit the City Crowds
ladder against ANSUR until that independent operator exists.

---

## 7. Reproduce

```sh
# local-only inputs; not committed
curl -L -o /tmp/ansur2/ANSUR_II_MALE_Public.csv \
  https://tools.openlab.psu.edu/publicData/ANSUR_II_MALE_Public.csv
curl -L -o /tmp/ansur2/ANSUR_II_FEMALE_Public.csv \
  https://tools.openlab.psu.edu/publicData/ANSUR_II_FEMALE_Public.csv

# ANSUR-only sections (hashes + split + all preset/baseline/coverage data)
PYTHONDONTWRITEBYTECODE=1 /opt/homebrew/bin/python3.13 \
  scripts/probe_persona_ansur2_validation.py --ansur-dir /tmp/ansur2

# + optional 69-fixture macro envelope (needs local official MHR NPZ)
PYTHONDONTWRITEBYTECODE=1 /opt/homebrew/bin/python3.13 \
  scripts/probe_persona_ansur2_validation.py \
  --ansur-dir /tmp/ansur2 \
  --mhr-rig /tmp/mhr-common/rig.npz --mhr-lod1 /tmp/mhr-lod1/lod1.npz

cargo test --locked -q -p foreplay-persona --test ansur_ii_validation_probe
```

The script compares input sizes/SHA-256 to the recorded constants before
reading; wrong files fail loudly. It emits only aggregates; no rows or subject
ids are written.

## 8. Files added this round

| file | role |
| --- | --- |
| `scripts/probe_persona_ansur2_validation.py` | reproducible ANSUR probe |
| `docs/persona/research/ansur-ii-validation.json` | aggregate receipt |
| `docs/persona/research/ansur-ii-validation.md` | this report |
| `crates/foreplay-persona/tests/ansur_ii_validation_probe.rs` | 4 pin tests |
| `docs/persona/research/anatomy-research.md` | follow-up pointer |
