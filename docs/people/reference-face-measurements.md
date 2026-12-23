# Reference face measurements: targets for Genny

The local character references (`~/Projects/persona/metahuman`) show what a
realistic adult face looks like at a level our generated people can be
compared with. This file records what was measured, how, and what the gap is
to master's scanned-face model and its controls.

**These are licence-unclear local reference models.** They are read for
measurements only. No mesh, weight, texture or raw vertex data is stored in
this file, in the JSON or anywhere in the repo. Do not redistribute them.

Generated reference data: [`reference-face-measurements.json`](reference-face-measurements.json)
(schema `genny.reference-face-measurements.v1`, written by
[`scripts/people/measure_reference_faces.py`](../../scripts/people/measure_reference_faces.py)).
Illustrated version with diagrams and charts: [`reference-face-measurements.html`](reference-face-measurements.html).
Per-reference fitted faces (170 GNM numbers + dense warp) are in [`reference-face-fits.md`](reference-face-fits.md).
The harness is additive; it does not ship geometry.

## Sources and the neutral head

| Reference | Source | Skin mesh | Eye mesh | Rig family |
|---|---|---|---|---|
| Mandy | `mandy V1.2.blend` | `Base female` | `Base_Eyes.L`, `Base_Eyes.R` | MetaHuman |
| Vicki | `vicki.blend` | `Base female` | `Base_Eyes` | MetaHuman |
| Nicole | `Nicole1.0.blend` | `MT_Smart_Body` | `Genesis 9 Eyes Mesh` | Daz Genesis 9 |
| James | `James_Sunderland.blend` | `James Mesh` | `Eyes Mesh` | Daz Genesis 9 |
| Jason | `Jason_concept/Jason-concept.blend` | `Jason Duval` | none | Daz Genesis 8 male |
| Tina | `MC Tina - Persona Authored Import/MC Tina - Authored Body and Face.glb` | `Head` prim 0 | `Head` prims 2+3 | MetaHuman (Persona export) |

All 14 `MC Tina - ...` GLB exports in the reference folder carry the same
Head skin POSITION bytes (`sha256 35cec3596f8f...`, 24,408 vertices); only one
was read. Hair, brows, lashes, teeth, clothes, glasses and other accessories
are never read (they are separate objects/primitives and excluded).

Neutral handling, done by the script:

- **MetaHuman and Daz `.blend`** — read with Blender 5.2.0 LTS
  `--background --factory-startup --disable-autoexec`. Armatures are put in
  REST, every modifier is bypassed (so no subdivision smoothing, displacement
  maps, masks or armature pose), and the shape-key reference cage is read.
  `facs_*` and `*EyeLook*` keys are set to 0; identity keys stay as saved —
  for Mandy that is `Mandy Head` + `eyesocket`, for Vicki `vicki new shape` +
  `Key 556`, and the eye meshes carry `Base_Body_Shape`, `Eye_Indent`,
  `Genesis8_1Female.Shape.Transferred`, `Key 4`. **Zeroing those eye identity
  keys pushes the eyeballs behind the lids** — the first run did that and
  wrongly measured a 4 mm fissure; the reported values use the identity keys.
- **Tina GLB** — read directly (Python standard library + NumPy), `Head`
  primitive 0 is skin, primitives 2 and 3 the two eyeballs, morph weights 0
  (neutral).
- Jason has no separate eyeball mesh, so all eye rows are `—` for him; his
  skin and profile measurements are still valid.

The cage is measured, not the subdivided/displaced render surface. This keeps
the result deterministic and free of texture-driven detail.

## Landmarks and how they are found

Coordinates: metres, **+X character left, +Y up, +Z forward**. The landmarks
below are reported in mm relative to the **nasion**, as (up, forward), so the
numbers do not depend on a source's scene placement.

The midsagittal profile is found by casting rays from the front at x = 0 for
every 0.25 mm of height, taking the frontmost triangle hit and a 5-tap mean
smoothing. Landmarks:

| Landmark | Definition (operational) |
|---|---|
| **nasion** | first local minimum above the nose tip (deepest point of the nasal root) |
| **glabella** | next local maximum above the nasion (most anterior brow point) |
| **pronasale** | most anterior point of the nose (profile maximum) |
| **subnasale** | first local minimum below the tip (columella meets upper lip) |
| **labrale superius** | next local maximum below subnasale (upper lip most anterior point) |
| **stomion** | next local minimum (lip contact) |
| **labrale inferius** | next local maximum (lower lip most anterior point) |
| **sublabiale** | next local minimum (mentolabial groove) |
| **pogonion** | next local maximum (most anterior chin point) |
| **menton** | below pogonion, the point of steepest rise of the smoothed profile (the chin's lower turn) |

A local extremum must be a maximum/minimum over ±1.2 mm and stand at least
0.05 mm from the previous landmark; consecutive landmarks are at least 0.8 mm
apart. `menton` is a slope maximum, not a separate local maximum. These are
operational definitions: a clinician's landmarks may differ by 1–2 mm.

### Measurements derived from the landmarks

| Metric | Definition |
|---|---|
| facial height | nasion → menton, vertical |
| upper face height | nasion → subnasale |
| lower face height | subnasale → menton |
| middle third | glabella → subnasale |
| upper/lower ratio | (N–Sn) / (Sn–Me) |
| nasal length | nasion → subnasale, straight-line |
| nose tip projection | pronasale.z − subnasale.z |
| nasal bridge projection | mid-dorsum front z − nasion.z |
| brow ridge | glabella.z − nasion.z |
| chin projection | pogonion.z − nasion.z |
| nasofrontal angle | glabella–nasion–pronasale |
| nasolabial angle | pronasale–subnasale–labrale superius |
| facial convexity | glabella–subnasale–pogonion |
| mentolabial angle | labrale inferius–sublabiale–pogonion |
| E-line | distance from lip to the pronasale–pogonion line (positive = behind) |
| face width (bizygomatic proxy) | maximum horizontal extent in the sn..glabella band for skin anterior to `nasion.z − 40 mm` (ears excluded) |
| jaw width (bigonial proxy) | the same, in the menton..stomion band |
| alar base width | half-prominence width of the horizontal section at subnasale + 1 mm (cheek baseline at x = ±30 mm) |
| nose width | widest horizontal section whose surface is more than 5 mm in front of the ±30 mm cheek baseline, across subnasale + 1..9 mm (the alar-wing span) |
| bridge width | half-prominence width of the horizontal section half way from nasion to tip (baseline ±20 mm) |

**Eyes.** For each eyeball mesh: a least-squares sphere gives the globe
radius and centre. The palpebral fissure is the set of 0.25 mm grid cells
where the eyeball sphere is in front of the skin surface (or the skin misses);
its extents give fissure width, height and area, and the mean heights of its
inner and outer edges give canthal tilt. IPD is the horizontal distance
between the two globe bounding-box centres; intercanthal is the distance
between the two inner fissure ends. `corneal apex − nasion` is the anterior
eyeball extent relative to the nasion; `glabella − corneal apex` is the brow
overhang over the front of the eye. The eye meshes include an outer eye shell
(MetaHuman's fitted eye is ~16.5 mm in radius), so these are mesh sizes, not
clinical eyeball sizes.

**Not measured, deliberately:** the upper third (trichion → glabella) needs a
hairline the hair covers; nostril aperture shape needs texture/UV landmarks
(the skin base meshes do not carry a separable aperture); bony orbital rim
dimensions and soft-tissue thickness need a skull/CT layer these references do
not provide.

## Per-reference results

### Midsagittal landmarks — mm relative to nasion (up / forward)

| landmark | Mandy | Vicki | Nicole | James | Jason | Tina |
|---|---|---|---|---|---|---|
| nasion | +0.0 / +0.0 | +0.0 / +0.0 | +0.0 / +0.0 | +0.0 / +0.0 | +0.0 / +0.0 | +0.0 / +0.0 |
| glabella | +13.0 / +1.1 | +24.3 / +2.5 | +17.3 / +2.6 | +14.8 / +3.5 | +11.5 / +1.2 | +12.8 / +0.7 |
| pronasale | -42.8 / +22.9 | -35.3 / +18.7 | -36.8 / +19.2 | -42.3 / +22.6 | -48.0 / +22.5 | -38.0 / +18.5 |
| subnasale | -61.8 / +4.8 | -51.0 / +0.7 | -51.3 / +4.7 | -62.0 / +3.8 | -66.8 / +3.9 | -51.3 / +4.8 |
| labrale_superius | -69.8 / +8.0 | -59.8 / +4.6 | -63.8 / +9.4 | -65.0 / +4.1 | -73.8 / +7.0 | -57.5 / +9.7 |
| stomion | -78.3 / +2.2 | -68.8 / -0.3 | -72.5 / +3.5 | -74.3 / -1.4 | -81.8 / +1.1 | -65.3 / -11.4 |
| labrale_inferius | -83.3 / +3.7 | -75.8 / +1.9 | -79.5 / +7.2 | -80.8 / +1.6 | -88.5 / +4.3 | -70.5 / +5.0 |
| sublabiale | -96.3 / -6.1 | -82.8 / -3.5 | -89.0 / -2.2 | -92.3 / -6.3 | -99.3 / -3.6 | -80.0 / -2.9 |
| pogonion | -105.5 / -5.1 | -90.3 / -2.1 | -99.8 / -0.0 | -104.5 / -4.3 | -113.0 / +1.3 | -90.0 / -0.6 |
| menton | -121.5 / -34.8 | -109.8 / -32.4 | -115.0 / -22.7 | -118.8 / -26.2 | -134.0 / -39.1 | -101.8 / -20.6 |

### Face and profile

| (mm) | Mandy | Vicki | Nicole | James | Jason | Tina |
|---|---|---|---|---|---|---|
| facial height (N–Me) | 121.5 | 109.8 | 115.0 | 118.8 | 134.0 | 101.8 |
| upper face (N–Sn) | 61.8 | 51.0 | 51.2 | 62.0 | 66.8 | 51.2 |
| lower face (Sn–Me) | 59.8 | 58.8 | 63.8 | 56.8 | 67.2 | 50.5 |
| middle third (G–Sn) | 74.8 | 75.2 | 68.5 | 76.8 | 78.2 | 64.0 |
| upper/lower | 1.03 | 0.87 | 0.80 | 1.09 | 0.99 | 1.01 |
| face width, bizygomatic proxy | 130.4 | 123.2 | 128.0 | 122.2 | 128.7 | 124.0 |
| jaw width, bigonial proxy | 110.5 | 92.5 | 95.2 | 95.0 | 99.4 | 95.6 |
| chin projection (Pog.z−N.z) | -5.1 | -2.1 | -0.0 | -4.3 | +1.3 | -0.6 |
| nasofrontal angle (°) | 147.2 | 146.2 | 143.7 | 138.6 | 149.1 | 150.8 |
| nasolabial angle (°) | 114.9 | 107.2 | 114.3 | 130.0 | 111.2 | 96.4 |
| facial convexity (°) | 164.4 | 177.2 | 172.7 | 169.0 | 174.9 | 168.3 |
| mentolabial angle (°) | 136.5 | 132.1 | 124.4 | 136.3 | 123.6 | 127.4 |
| upper lip to E-line | +2.6 | +4.5 | +1.5 | +7.9 | +6.8 | +1.6 |
| lower lip to E-line | +1.1 | +1.4 | -1.0 | +4.0 | +4.7 | +1.5 |

### Nose

| nasal (mm) | Mandy | Vicki | Nicole | James | Jason | Tina |
|---|---|---|---|---|---|---|
| nasal length (N–Sn) | 61.9 | 51.0 | 51.5 | 62.1 | 66.9 | 51.5 |
| tip projection (Prn.z−Sn.z) | 18.1 | 18.0 | 14.6 | 18.8 | 18.6 | 13.7 |
| bridge projection at mid-dorsum | 10.8 | 8.9 | 9.3 | 11.2 | 12.0 | 4.5 |
| bridge width (half-prominence) | 21.0 | 18.0 | 18.0 | 21.0 | 23.0 | 17.0 |
| alar base width (half-prominence, Sn+1) | 35.0 | 29.0 | 28.0 | 38.0 | 39.0 | 24.0 |
| nose width (alar wings, band max) | 41.0 | 31.0 | 32.0 | 49.0 | 45.0 | 26.0 |

### Eyes

| eye (mm, °) | Mandy | Vicki | Nicole | James | Jason | Tina |
|---|---|---|---|---|---|---|
| IPD | 62.6 | 61.7 | 59.3 | 58.2 | — | 61.9 |
| intercanthal | 36.1 | 37.2 | 40.3 | 38.8 | — | 40.4 |
| fissure width | 29.0 | 27.5 | 20.5 | 21.9 | — | 24.9 |
| fissure height | 9.9 | 9.8 | 7.5 | 9.2 | — | 11.4 |
| fissure area (mm²) | 201.8 | 182.9 | 122.9 | 151.4 | — | 227.8 |
| canthal tilt (°) | 3.4 | 3.0 | -0.5 | 3.5 | — | 3.1 |
| globe sphere radius | 16.5 | 16.5 | 11.9 | 12.4 | — | 15.0 |
| corneal apex − nasion z | -9.8 | -10.0 | -4.1 | -11.3 | — | -9.2 |
| glabella − corneal apex z | 10.8 | 12.5 | 6.8 | 14.8 | — | 9.8 |

Jason has no eyeball mesh; his eye values are blank, so the eye aggregate has n = 5
(1 male). Some brow-over-cornea values differ slightly from the eye table because
brow ridge is a profile measure and the brow's anterior point is not exactly
above the eye.

## Aggregates (do not treat as population norms)

| aggregate | female range (mean) | male range (mean) | all range (mean) |
|---|---|---|---|
| facial_height_mm | 101.8–121.5 (112.0) | 118.8–134.0 (126.4) | 101.8–134.0 (116.8) |
| upper_face_height_mm | 51.0–61.8 (53.8) | 62.0–66.8 (64.4) | 51.0–66.8 (57.3) |
| lower_face_height_mm | 50.5–63.8 (58.2) | 56.8–67.2 (62.0) | 50.5–67.2 (59.5) |
| middle_third_mm | 64.0–75.2 (70.6) | 76.8–78.2 (77.5) | 64.0–78.2 (72.9) |
| upper_face_to_lower_ratio | 0.8–1.0 (0.9) | 1.0–1.1 (1.0) | 0.8–1.1 (1.0) |
| face_width_bizygomatic_mm | 123.2–130.4 (126.4) | 122.2–128.7 (125.5) | 122.2–130.4 (126.1) |
| jaw_width_bigonial_mm | 92.5–110.5 (98.5) | 95.0–99.4 (97.2) | 92.5–110.5 (98.0) |
| chin_projection_mm | -5.1–-0.0 (-1.9) | -4.3–1.3 (-1.5) | -5.1–1.3 (-1.8) |
| nasal_length_mm | 51.0–61.9 (54.0) | 62.1–66.9 (64.5) | 51.0–66.9 (57.5) |
| nose_tip_projection_mm | 13.7–18.1 (16.1) | 18.6–18.8 (18.7) | 13.7–18.8 (16.9) |
| nasal_bridge_projection_mm | 4.5–10.8 (8.4) | 11.2–12.0 (11.6) | 4.5–12.0 (9.5) |
| nasal_bridge_width_mm | 17.0–21.0 (18.5) | 21.0–23.0 (22.0) | 17.0–23.0 (19.7) |
| alar_base_width_mm | 24.0–35.0 (29.0) | 38.0–39.0 (38.5) | 24.0–39.0 (32.2) |
| nose_width_mm | 26.0–41.0 (32.5) | 45.0–49.0 (47.0) | 26.0–49.0 (37.3) |
| nasofrontal_angle_deg | 143.7–150.8 (147.0) | 138.6–149.1 (143.8) | 138.6–150.8 (145.9) |
| nasolabial_angle_deg | 96.4–114.9 (108.2) | 111.2–130.0 (120.6) | 96.4–130.0 (112.3) |
| facial_convexity_deg | 164.4–177.2 (170.7) | 169.0–174.9 (171.9) | 164.4–177.2 (171.1) |
| mentolabial_angle_deg | 124.4–136.5 (130.1) | 123.6–136.3 (129.9) | 123.6–136.5 (130.0) |
| ipd_mm | 59.3–62.6 (61.4) | 58.2–58.2 (58.2) | 58.2–62.6 (60.7) |
| intercanthal_mm | 36.1–40.4 (38.5) | 38.8–38.8 (38.8) | 36.1–40.4 (38.5) |
| eye_fissure_width_mm | 20.5–29.0 (25.5) | 21.9–21.9 (21.9) | 20.5–29.0 (24.8) |
| eye_fissure_height_mm | 7.5–11.4 (9.6) | 9.2–9.2 (9.2) | 7.5–11.4 (9.6) |
| canthal_tilt_deg | -0.5–3.4 (2.2) | 3.5–3.5 (3.5) | -0.5–3.5 (2.5) |
| globe_radius_mm | 11.9–16.5 (15.0) | 12.4–12.4 (12.4) | 11.9–16.5 (14.5) |
| brow_over_cornea_mm | 6.8–12.5 (10.0) | 14.8–14.8 (14.8) | 6.8–14.8 (11.0) |

The full per-reference records (eye left/right detail, the 10 landmarks,
metrics) are in the JSON. The male group is only two faces (one with eyes), the
female group four; these are not a representative sample and the references
do not agree on a single "perfect" face.

## How master compares

Master at `scan_face = 1.0`, `face_variety = 0.0`, `sculpted_head = 0.0`,
`head_size = 0.0` — the exact mean scanned woman and man, neutral rest skin —
measured with [`FaceMeasure`](../../crates/foreplay-people/src/face_measure.rs)
by `cargo run --release -p foreplay-people --example face_measure`. The same
definitions as the Python harness are used (checked: the mean woman's nasion,
glabella, facio-lingual landmarks and angles match the Python values on the
same mesh).

| metric (mm / °) | master mean woman | master mean man | ref. female mean (range) | ref. male mean (range) |
|---|---|---|---|---|
| facial height | 125.3 | 129.5 | 112.0 (101.8–121.5) | 126.4 (118.8–134.0) |
| upper face | 54.3 | 55.8 | 53.8 (51.0–61.8) | 64.4 (62.0–66.8) |
| lower face | 71.0 | 73.8 | 58.2 (50.5–63.8) | 62.0 (56.8–67.2) |
| upper/lower | 0.76 | 0.76 | 0.92 (0.80–1.03) | 1.04 (0.99–1.09) |
| middle third | 69.0 | 73.5 | 70.6 (64.0–75.2) | 77.5 (76.8–78.2) |
| nasal length | 54.9 | 56.5 | 54.0 (51.0–61.9) | 64.5 (62.1–66.9) |
| tip projection | 14.2 | 14.9 | 16.1 (13.7–18.1) | 18.7 (18.6–18.8) |
| bridge projection | 11.3 | 12.6 | 8.4 (4.5–10.8) | 11.6 (11.2–12.0) |
| bridge width | 22 | 22 | 18.5 (17–21) | 22 (21–23) |
| brow ridge | 2.15 | 2.39 | 1.7 (0.7–2.6) | 2.3 (1.2–3.5) |
| chin projection | +5.8 | +5.7 | −1.9 (−5.1–0.0) | −1.5 (−4.3–+1.3) |
| face width | 137.2 | 137.3 | 126.4 (123.2–130.4) | 125.5 (122.2–128.7) |
| jaw width | 122.4 | 122.0 | 98.5 (92.5–110.5) | 97.2 (95.0–99.4) |
| alar base width | 32 | 36 | 29.0 (24–35) | 38.5 (38–39) |
| nose width | 38 | 40 | 32.5 (26–41) | 47.0 (45–49) |
| nasofrontal angle | 140.5 | 140.3 | 147.0 (143.7–150.8) | 143.8 (138.6–149.1) |
| nasolabial angle | 122.3 | 124.3 | 108.2 (96.4–114.9) | 120.6 (111.2–130.0) |
| facial convexity | 171.0 | 170.5 | 170.7 (164.4–177.2) | 171.9 (169.0–174.9) |
| mentolabial angle | 138.6 | 142.2 | 130.1 (124.4–136.5) | 129.9 (123.6–136.3) |

A 40-seed survey of `PersonRecipe::random_scanned` (the same measurement;
37/40 seeds produced all ten landmarks — see below) gives:

| metric | master scanned range (37 seeds) | reference range (all 6) |
|---|---|---|
| facial height | 111.8–148.8 (mean 128.0) | 101.8–134.0 |
| upper face | 48.2–66.5 (55.8) | 51.0–66.8 |
| lower face | 59.5–93.8 (72.2) | 50.5–67.2 |
| upper/lower | 0.60–1.00 (0.79) | 0.80–1.09 |
| nasal length | 49.3–67.3 (56.6) | 51.0–66.9 |
| tip projection | 10.3–19.1 (14.8) | 13.7–18.8 |
| brow ridge | 0.4–4.6 (2.3) | 0.7–3.5 |
| chin projection | 1.2–10.8 (5.6) | −5.1–+1.3 |
| face width | 122.6–150.7 (136.1) | 122.2–130.4 |
| jaw width | 105.7–135.9 (120.6) | 92.5–110.5 |
| nose width | 35–47 (40.1) | 26–49 |
| nasolabial angle | 110.4–126.8 (120.9) | 96.4–130.0 |

The gaps that repeat over both the means and the distribution:

1. **Lower face is too long relative to the upper face.** Master means 0.76
   vs female 0.92 and male 1.04; the random range ends at 1.00. This is the
   largest proportional gap.
2. **Chin is too far forward.** Mean +5.8 mm vs −1.9 (female) and −1.5 (male);
   no reference female reaches positive values; only 1 of 37 scanned seeds
   falls below 1.2 mm.
3. **Face and jaw are too wide.** Face width +10.8 mm over the female mean and
   outside every reference; jaw +23.9 mm over the female mean (a 24% shift),
   the whole scanned range above the female mean.
4. Nose: tip projection is 2 mm under the female mean, bridge is ~3 mm ahead
   of it, ear-to-ear nose width is +5.5 mm, and the nasolabial angle is ~14°
   more upturned than the female mean. Small but systematic.
5. Heights (facial height, middle third) and nasal length sit inside the
   reference ranges; brow ridge, bridge width, convexity and mentolabial angle
   are close.

## What exists to control it

`ScanFaces` gives 170 GNM identity numbers, and `ScanFaces::shape` adds 16
orthogonalised `ScanFeature` sliders (all measured on the people mesh, in
standard deviations; the other features stay put). `ScanFeature::measure`
on the mean scanned woman (mm): FaceWidth 74.8 (half width), JawWidth 65.2,
ChinWidth 46.9, FaceLength 117.8, EyeHeight 8.7, EyeWidth 26.3, EyeSpacing
20.7, EyeTilt −0.1, NoseWidth 17.7, NoseLength 50.5, NoseTip 17.9,
NoseBridge 11.9, MouthWidth 26.1, LipFullness 18.4, ChinForward −4.9,
BrowRidge 13.9.

`cargo run --release -p foreplay-people --example face_measure -- features`
prints the measured change at **+2 SD** for every slider on the mean scanned
woman (mm or degrees):

```
feature              facialH upF   loF   nasalL tipProj browR chinP faceW  jawW   noseW  bridgeW brProj nasolab
FaceWidth            -0.7    0.2   -1.0    0.2    0.3    0.2   -0.3    4.7    1.5    0.0    0.0    0.2   -0.4
JawWidth              2.0    0.3    1.7    0.2   -0.1   -0.0   -0.6   -1.3    2.4    0.0    0.0   -0.3    1.8
ChinWidth             1.7   -0.8    2.5   -0.7   -0.1   -0.2    0.8    0.8    3.9    1.0    0.0    0.2   -1.2
FaceLength            4.8   -1.0    5.8   -1.1    0.2    0.2    0.3   -0.9    0.6    0.0    0.0   -0.1   -0.1
EyeHeight             0.0    0.0    0.0   -0.0   -0.1   -0.2    0.0   -1.1   -0.1    0.0    0.0    0.2    0.1
EyeWidth             -1.0    0.0   -1.0    0.0    0.1    0.2   -0.1    0.5    1.1    0.0    0.0    0.2   -0.2
EyeSpacing           -0.5   -0.3   -0.2   -0.3    0.0   -0.2   -0.7    0.4    0.6    1.0    0.0   -0.3   -0.2
EyeTilt              -0.7   -0.5   -0.2   -0.5   -0.0    0.1    0.3    0.8    0.2    0.0    0.0   -0.4   -1.4
NoseWidth            -0.7   -1.7    1.0   -1.7   -0.1    0.3    0.4   -1.4    0.3    4.0    0.0    0.0   -2.3
NoseLength            0.0    4.5   -4.5    4.4   -0.1   -0.1   -1.0   -0.7   -0.6    2.0    0.0   -0.1    1.9
NoseTip               1.5    1.5    0.0    1.4    3.3    0.1   -0.4   -0.7   -0.2   -1.0    0.0    1.6   -5.8
NoseBridge            1.7    2.3   -0.5    1.9    0.2   -1.8   -3.0   -2.3   -5.0    0.0    0.0   -1.8    2.8
MouthWidth           -0.2   -0.3    0.0   -0.0   -0.5   -0.0    1.9   -1.0   -0.6    1.0    0.0    1.0   -0.2
LipFullness           0.5   -0.7    1.3   -0.8    0.1    0.1    0.3    0.3   -0.2    0.0    0.0   -0.3   -6.4
ChinForward          -1.0   -0.2   -0.8   -0.3    0.3    0.2    2.8   -1.1   -0.3    0.0    0.0   -0.0   -1.7
BrowRidge            -0.2   -0.5    0.2   -0.4   -0.2    1.6    0.9   -1.3   -0.1    0.0    0.0    0.6    0.5
```

(columns: facial height, upper face, lower face, nasal length, tip
projection, brow ridge, chin projection, face width, jaw width, nose width,
bridge width, bridge projection, nasolabial angle.)

### Control coverage and measured gaps

| Measured target | Available now | Verdict |
|---|---|---|
| facial height, upper/lower face | `FaceLength` (+4.8 mm total at +2 SD, almost all in the lower face: lower +5.8, upper −1.0) | **partial** — one total-length slider, no separate thirds. At −2 SD `FaceLength` would shorten the lower face ~11.6 mm (ratio ~0.85) but shortens the whole face too; proportion is not a dedicated target. |
| bizygomatic width | `ScanFeature::FaceWidth` (+4.7 mm at +2 SD) | controllable but **mean is +10.8 mm over the female reference**: about −4.6 SD, outside the everyday ±2 SD range. |
| bigonial width | `ScanFeature::JawWidth` (+2.4 mm at +2 SD) | controllable but **mean is +23.9 mm over the female reference**: about −20 SD. Slider cannot reach the reference. |
| chin projection | `ScanFeature::ChinForward` (+2.8 mm at +2 SD) | controllable but **mean is +7.5 mm over the female reference**: about −5.5 SD. |
| nasal length | `ScanFeature::NoseLength` (+4.4 mm at +2 SD) | covered (mean inside reference range). |
| tip projection | `ScanFeature::NoseTip` (+3.3 mm at +2 SD) | covered; tip rotation changes with it (nasolabial −5.8° at +2 SD). |
| tip rotation / nasolabial angle | no dedicated slider; `NoseTip` (and lip sliders, cross-talk) | **missing as an independent control**; mean is ~14° above female reference. |
| bridge projection, width | `NoseBridge` moves projection (−1.8 mm) and also widths; width has no own feature | partial. |
| nose width (alar wings) | `ScanFeature::NoseWidth` (+4.0 mm at +2 SD) | covered (same vertex region as feature vertex 780). |
| alar base width | none directly (nose width partly moves it) | **no control for the base of the nose distinct from the wings**; mean in reference range. |
| brow ridge | `BrowRidge` (+1.6 mm at +2 SD) | covered; mean near female mean. |
| eye fissure width / height / tilt / spacing | `ScanFeature::EyeWidth`, `EyeHeight`, `EyeTilt`, `EyeSpacing` act on the eyelid-region vertices | sliders exist and mean feature values (26.3, 8.7, −0.1, 20.7 mm) sit inside the measured fissure ranges (20.5–29.0, 7.5–11.4, −0.5–+3.5°, 36–40 mm full intercanthal). **Can't verify the aperture itself**: `Person` has no eyeball mesh, so `FaceMeasure` cannot see a fissure. |
| IPD, globe position, protrusion | **nothing in `ScanFeature`** | **missing**. Measured references: IPD 58.2–62.6 mm; corneal apex 4.1–11.3 mm behind nasion; glabella 6.8–14.8 mm over the corneal apex. Persona's `FaceControls` (`eye_forward`, `eye_scale`, `socket_*`) are the only related knobs, and are tuned by eye, not measured. |
| eye-socket / orbital rim size | no `ScanFeature`; Persona `FaceControls` has `socket_height`, `socket_width`, `socket_rim` | **no measured target mirrored in this crate**; references cannot measure the bony orbit from skin alone. |
| nostril shape, upper third, soft tissue | — | **not measured** (see limits). |

The sliders are *orthogonal on the 16 land­mark measures*, not on all real
face shape: e.g. `NoseBridge` also moves face width −5.0 mm, jaw −2.3 mm and
chin −3.0 mm at +2 SD; `NoseLength` moves upper/lower face ±4.5 mm. Cross-talk
is part of what the measured table makes visible.

## What is in the repo now

- [`scripts/people/measure_reference_faces.py`](../../scripts/people/measure_reference_faces.py)
  — reads the six references under Blender (GLB without the importer) and
  writes the JSON. Run with:
  ```sh
  /Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup \
      --disable-autoexec --python scripts/people/measure_reference_faces.py -- \
      --refs-root "$HOME/Projects/persona/metahuman" \
      --out docs/people/reference-face-measurements.json
  ```
- [`crates/foreplay-people/src/face_measure.rs`](../../crates/foreplay-people/src/face_measure.rs)
  — `FaceLandmark`, `FaceMeasure::measure(vertices, triangles)`,
  `FaceMeasure::of_person(&Person)`, `midsagittal_profile(...)`, and derived
  height / angle / projection methods. Same landmark definitions as the Python
  harness; it uses the neutral `Person::body.rest_positions`, so expressions
  do not move the landmarks.
- [`crates/foreplay-people/examples/face_measure.rs`](../../crates/foreplay-people/examples/face_measure.rs)
  — prints the mean scanned woman/man and, with `features`, the slider table:
  ```sh
  cargo run --release -p foreplay-people --example face_measure
  cargo run --release -p foreplay-people --example face_measure -- features
  ```
- [`crates/foreplay-people/tests/face_measure.rs`](../../crates/foreplay-people/tests/face_measure.rs)
  — landmarks strictly ordered, profile plausible, deterministic, neutral
  under `set_face`, and `FaceWidth`/`JawWidth`/`FaceLength`/`NoseLength`/
  `NoseTip`/`NoseWidth` move their measured targets at +2 SD.

Validation on this branch:

```
cargo test  -p foreplay-people --test face_measure     # 3 passed (40 s, debug)
cargo check -p foreplay-people --all-targets           # clean
scripts/people/measure_reference_faces.py              # 6 references -> JSON
```

No generative default was changed. Six licence-unclear references with a
biased 4-woman/2-man sample are evidence of a gap, not a fitted population
model; using them to re-centre GNM would be speculative. **Next concrete
step**, when the lead wants it: a small explicit `ScanFace` target (or a
`ScanFeature`-independent shape) for (a) lower-face/upper-face proportion,
(b) bizygomatic/bigonial width and (c) chin projection — all three are outside
the reach of their current sliders at the current mean. The eye-socket/globe
targets need eyeball geometry attached to a Person first (Persona's
`people_face`), otherwise they cannot be measured or verified end to end.

## Limitations and approximations

- **Small, biased, licence-unclear sample.** Four women (2 MetaHuman, 1 Daz
  Genesis 9, 1 Tina export) and two men (1 Genesis 9, 1 Genesis 8); only five
  have eyeballs. Not a population survey; do not average them into "the"
  ideal face. No source model is redistributed.
- **Neutral cage, not render surface.** Subdivision, displacement maps and
  masks are bypassed. The base cage is what every reference has in common; a
  subdivided surface could shift landmarks by fractions of a millimetre.
  MetaHuman identity depends on shape keys, so "zero all shape keys" would
  measure a different (template) person — the script zeroes only expression
  and gaze keys.
- **Operational landmarks.** `menton` = steepest chin turn; subnasale and
  stomion are profile extrema; the upper third (trichion) is unmeasurable
  because hair covers the hairline. Planar widths are surface proxies, not
  bone measurements: "bizygomatic" and "bigonial" exclude everything behind
  `nasion.z − 40 mm`, which excludes the ears but also cuts the rear of the
  arch.
- **Half-prominence widths.** Alar base / bridge widths assume the cheek
  baseline at ±30 / ±20 mm; the base meshes have no sharp alar crease.
  `nose_width` uses a 5 mm-above-baseline threshold instead. Widths step in
  1 mm grid cells (so are reported as whole mm).
- **Eyes.** The globe is fitted as a least-squares sphere to an outer eye
  shell (MetaHuman 16.5 mm radius); palpebral fissure is "eyeball in front of
  skin" on a 0.25 mm grid, so the cornea bulge and lid contact are
  approximated. Canthal tilt uses the edge cell means (0.25 mm). Jason has no
  eye mesh.
- **Dynamic range of the landmark finder.** On 40 `random_scanned` seeds, 37
  produced all ten landmarks; seeds 12, 26 and 31 return `None` (no separable
  nasion, chin or mentolabial turn in the scanned noise). The strict alternating
  extrema rule is intentionally conservative: an honest refusal instead of a
  guessed landmark.
- `head_size`/rig scale differs between sources (Tina's head is small: facial
  height 101.8 mm). Absolute mm are reported as measured; ratios are safer for
  cross-source comparisons.
