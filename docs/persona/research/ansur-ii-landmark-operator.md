# ANSUR II landmark-matched surface operator on MHR skin (round 17)

**Executed:** 2026-12-21 CST · **Owner:** `anatomy-research`
**Follows:** [ansur-ii-validation.md](ansur-ii-validation.md) (round 16, raw
City Crowds / `PersonaBodyPreset` baseline)
**Addresses:** the next sentence of A3: measure ANSUR definitions on **MHR skin**
instead of comparing unlike operators.

**Status:** bounded operator implemented and run. **A3 still not passed.**
Controlling the biggest definition mismatches does **not** remove the large
residual; 11 of 18 preset×part cells improve, 7 get worse, and the mean
median error moves from 12.78 to 13.64 cm. Since surface-vs-hull is tiny
(median 0.16 cm), this is evidence of real cross-sectional/volume error in the
existing six fitted MHR preset bodies, not just a slice/hull definition
artefact. Caveats: the six MHR states are fits to City Crowds targets (not
ANSUR), and breathing/posture/tape tension are still unmatched.

**Round-18 follow-up:** [ansur-ii-subject-fit-pilot.md](ansur-ii-subject-fit-pilot.md) uses this operator in a 20-subject per-subject identity20+skeleton fit; held-out width/depth improves 4.65→2.49 cm mean median error, while A3 remains open.

**Artifacts**

- Probe: [`scripts/probe_persona_ansur2_landmark_operator.py`](../../../scripts/probe_persona_ansur2_landmark_operator.py)
- Aggregate receipt: [ansur-ii-landmark-validation.json](ansur-ii-landmark-validation.json)
  (46 KB; no raw rows/no subject ids)
- Pin test: [`crates/foreplay-persona/tests/ansur_ii_landmark_probe.rs`](../../../crates/foreplay-persona/tests/ansur_ii_landmark_probe.rs)
- This report

No runtime code changed. Raw ANSUR CSVs stay `/tmp/ansur2`; official MHR arrays
stay `/tmp` only.

---

## 1. The operator (what "ANSUR-matched" means here)

Input: the same public ANSUR II CSVs and the same deterministic 80/20 held-out
split as round 16 (male 825 heldout / 3257 train; female 372 / 1614; hash rule
`sha256('foreplay-ansur2-r16|'+sex+'|'+subjectid)[0] % 5 == 0`). Hash checks
and units are the round-16 checks (mm → cm; `weightkg` is actually
hectograms). No new ANSUR download is needed.

The six MHR skin states are the six **fitted** states from
`mhr-identity-parity-probe.json` `fit.tiers[].identity20` + `skeleton`
(identity45 = identity20, zeros for head/hand identity). They reproduce the
six City Crowds ladder girth targets under the round-16 operator to
**≤0.003 cm** (checked and recorded per preset in this probe). They are not the
City Crowds source characters; they are MHR bodies fitted to their six
measurement vectors.

**Bounded ANSUR landmark match (per part, per held-out subject):**

- floor: `min(y)` of the MHR rest-pose skinned vertices (cm);
- plane height: `y_slice = floor + subject's own ANSUR landmark height`;
  - chest: `chestheight` — vertical distance standing surface → chest point
    anterior (report §(26)); circumference is ANSUR `chestcircumference`
    (§24, "maximum horizontal circumference … at the level of chest point,
    anterior", fullest chest; nipple level for males in ANSUR);
  - waist: `waistheightomphalion` — vertical distance floor → anterior
    omphalion (§90); circumference is `waistcircumference` (§87, tape over
    all omphalion landmarks, i.e. **navel**, not natural waist);
  - hip: `buttockheight` — vertical distance floor → buttock point, right
    lateral landmark (§18); circumference is `buttockcircumference` (§16,
    greatest buttock prominence);
- contour: intersect every MHR triangle with the horizontal plane
  (`min(d)<0<max(d)`), compute crossing points on the two crossed edges, stitch
  crossings by shared **mesh edge id** into closed cycles. Select the loop
  with the largest projected perimeter as the torso loop; smaller arm/hand
  loops at the same plane are ignored. This is a **true surface section**, not
  a convex hull.
- reported geometry: loop perimeter = closed polyline length in cm; x extent =
  width, z extent = depth; shoelace polygon area in cm².
- loop sanity: 3,165 slices total; loop count min 1, median 3, max 9. At the
  ANSUR chest plane the torso + two arms appear as 3 separate loops; at waist
  the arms/hands add loops (median 5); at hip there is usually one torso loop.
- secondary comparisons (not a validation gate): ANSUR `chestbreadth`/
  `chestdepth`, `waistbreadth`/`waistdepth`, `hipbreadth`/`buttockdepth`.
  Warning from the report: ANSUR chest breadth is taken with hands-on-hips
  and **tissue compressed at maximal inspiration**, so it is not a like-for-
  like relaxed tape/cross-section breadth.

**Still unmatched / explicit remaining gaps**

- no actual surface landmark point on the MHR mesh for omphalion / chest point
  anterior / buttock point — only the subject's vertical landmark height is
  matched; the horizontal location is implicit in the plane;
- respiration, posture, skin/tape compression are not modelled (MHR rest pose;
  ANSUR chest at quiet respiration; chest breadth compressed);
- shoulder biacromial/bideltoid widths and limb lengths have no matched
  operator here and are excluded from all error claims;
- no per-subject MHR latent fit to ANSUR landmarks was attempted: the six
  bodies are fixed fitted presets, evaluated against held-out adults within
  ±2.5 cm of the preset stature (same band as round 16). This tests the
  presets, not the expressive capacity of the MHR parameterisation.

---

## 2. Result — old (round-16) vs ANSUR-matched surface loop

Cells are **median / P90 absolute error in cm** over held-out subjects in the
same-sex ±2.5 cm stature band. "Old" re-measures the **same fitted MHR body**
with the round-16 operator (fixed City Crowds slice heights + convex hull
after arm-dominant triangle removal; reproduces the preset target). "New" is
the ANSUR-height surface-loop operator above.

| preset | n | chest old → new | waist old → new | hip old → new |
| --- | ---: | ---: | ---: | ---: |
| male_under | 234 | 6.05/15.58 → **8.66/21.87** | 8.86/19.88 → **6.77/15.82** | 5.75/13.11 → **4.95/11.87** |
| male_normal | 234 | 8.35/17.95 → **6.81/16.72** | 7.90/16.02 → **7.75/18.31** | 4.94/11.59 → **6.62/15.42** |
| male_over | 241 | 15.45/26.15 → **27.28/41.05** | 29.36/43.66 → **40.20/54.71** | 31.82/40.62 → **26.43/35.95** |
| female_under | 115 | 7.03/18.71 → **14.04/29.18** | 15.37/29.13 → **7.81/18.88** | 13.54/23.04 → **11.46/21.47** |
| female_normal | 115 | 5.44/12.46 → **10.10/25.17** | 7.99/21.65 → **5.80/14.02** | 5.65/14.75 → **4.25/12.88** |
| female_over | 116 | 15.45/23.90 → **11.95/22.16** | 18.48/28.18 → **22.61/32.76** | 22.65/29.55 → **22.09/29.05** |

**Aggregate over 18 cells (6 presets × 3 parts):**

- median-improved cells **11 / 18**; P90-improved **10 / 18**;
- mean of per-cell median absolute error: **12.78 → 13.64 cm**;
- median of per-cell median absolute error: 8.60 → 9.38 cm;
- mean P90: 22.55 → 24.29 cm;
- per-part mean (of per-preset medians): chest **9.63 → 13.14** (worse),
  waist 14.66 → 15.16 (about flat), hip **14.06 → 12.63** (better).

The largest regressions are male_over chest (+11.83 cm) and waist (+10.84),
female_under chest (+7.01), female_normal chest (+4.66), male_over p90 chest
(+14.9). The largest improvements are female_under waist (−7.56), male_over
hip (−5.39), female_over chest (−3.50), male_normal chest (−1.54),
male_under waist (−2.09).

**Why this matters (definition mismatch vs true error):**

1. **Height placement was a real definition mismatch.** The round-16 City
   Crowds slices sat about 9–13 cm above the ANSUR landmark heights (e.g. male
   chest 139.1 vs ANSUR chest height median 128.9; waist 118.4 vs 105.5; hip
   97.9 vs 88.5). Applying the ANSUR heights changes many cells by multiple cm
   (both directions). So round-16 errors cannot be read as pure shape error.
2. **Convex hull vs true surface is not the driver.** Across all 3,165 slices
   the same-loop convex hull differs from the surface-loop perimeter by only
   **median 0.16 cm / P90 1.01 cm**. Recomputing the old hull algorithm at the
   ANSUR planes gives nearly the matched-loop errors (e.g. male_normal chest
   6.82 vs 6.81; male_over chest 26.22 vs 27.28) — the surface contour adds
   little.
3. **After controlling both, dependence remains large.** The matched operator
   still has median errors 4.25–40.20 cm and P90 up to 54.71 cm. This is not
   consistent with "the whole gap was definitions". It points to real
   cross-sectional/volume difference between the six fitted MHR bodies and
   ANSUR adults at the same landmarks — or at least a failure of those fixed
   fitted presets to generalize. It does not by itself falsify the MHR
   parameterization (the fits were optimized to City Crowds targets; no
   ANSUR latent fit exists yet).

---

## 3. Width / depth / area — a volume-like check

Secondary ANSUR caliper comparators (median absolute error in cm, width/depth;
same band, same matched operator). Breath/compression caveat above applies;
only indicative.

| preset | chest width/depth | waist width/depth | hip width/depth |
| --- | ---: | ---: | ---: |
| male_under | 4.73 / 1.98 | 2.18 / 2.62 | 3.57 / 2.44 |
| male_normal | 7.65 / 2.10 | 2.67 / 3.96 | 4.61 / 2.42 |
| male_over | 14.25 / 10.30 | 12.26 / 16.57 | 13.46 / 3.84 |
| female_under | 2.26 / 5.37 | 2.21 / 1.65 | 2.72 / 2.11 |
| female_normal | 2.51 / 3.70 | 2.41 / 2.45 | 2.07 / 2.01 |
| female_over | 8.05 / 2.97 | 8.02 / 9.49 | 11.78 / 4.61 |

Across all 18 cells, median width error is 2.07–14.25 cm and median depth error
1.65–16.57 cm. `male_over` is too deep/broad at chest and waist; `female_over`
is too wide at hip and waist; `male_normal` chest is mostly too wide (7.65 cm
width vs 2.10 depth). This supports genuine width/volume error after the
landmark match rather than only a perimeter convention.

Area check (crude, because ANSUR has no cross-section area): compared the
surface-loop polygon area with the ellipse area `π/4 × ANSUR breadth × depth`
at the same plane. Median absolute area error by cell is **65–792 cm²**
(largest for male_over chest 766 and waist 792). This is another
shape/fullness warning; the ellipse is only an approximation, so do not treat
it as an ANSUR validation target.

At the same time, ANSUR waistbreadth/waistdepth are caliper distances and not
identical to the surface x/z extents; the chest breadth was compressed at
max inspiration. So these numbers diagnose direction but are not the A3 gate.

---

## 4. Honest bottom line for A3

- **Definition mismatch identified and bounded:** slice height and garment
  hull were large confounds in round 16; moving to ANSUR landmark heights +
  exact surface contours is now implemented.
- **But the residual is not explained by those defs:** matched-operator errors
  remain large; hull/surface is tiny; therefore the six fitted MHR preset
  bodies have real cross-sectional/volume mismatch to ANSUR at these
  landmarks. No A3 pass.
- **Remaining definition error that could still inflate the residual:**
  unmatched exact surface landmark, posture/respiration, tape tension, chest
  breadth protocol. Waist/hip use the cleanest definitions; they still miss
  (waist medians up to 40.2 cm, hip up to 26.4 cm for the over presets).
- **Next step (not done):** per-subject identity20 + skeleton fit to ANSUR
  landmark-matched measures on train, score 8 held-out measures; only then
  ask whether MHR can represent ANSUR adults. If it can, refit the presets
  from ANSUR (allowed as calibration data) rather than from City Crowds.

---

## 5. Reproduce

```sh
# local-only inputs: /tmp/ansur2/{ANSUR_II_MALE_Public,ANSUR_II_FEMALE_Public}.csv
#                     /tmp/mhr-common/rig.npz, /tmp/mhr-lod1/lod1.npz
PYTHONDONTWRITEBYTECODE=1 /opt/homebrew/bin/python3.13 \
  scripts/probe_persona_ansur2_landmark_operator.py
cargo test --locked -q -p foreplay-persona --test ansur_ii_landmark_probe
```

The script hash-checks both ANSUR CSVs (same as round 16), both MHR NPZ files
(rig sha `58edb5…`, lod1 sha `c49c…`), and the identity-probe receipt; it fails
loudly on mismatch. It writes a 46 KB aggregate-only receipt.

## 6. Files added this round

| file | role |
| --- | --- |
| `scripts/probe_persona_ansur2_landmark_operator.py` | ANSUR-height surface-loop operator probe |
| `docs/persona/research/ansur-ii-landmark-validation.json` | aggregate-only receipt |
| `docs/persona/research/ansur-ii-landmark-operator.md` | this report |
| `crates/foreplay-persona/tests/ansur_ii_landmark_probe.rs` | pin tests |
| `docs/persona/research/anatomy-research.md` | follow-up pointer |
