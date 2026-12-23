# Reference-form measurements for Genny

Status: measured from the user-provided local reference assets; **numbers and an original script only** in the repository.
Schema: `genny.reference-form-measurements/1.0`. Machine-readable source: [reference-form-measurements.json](reference-form-measurements.json). The JSON holds per-reference values, definitions and validation flags for all metrics; this page is the readable summary. Illustrated version with charts: [reference-body-measurements.html](reference-body-measurements.html).

> **Source and rights caveat.** The local references are mixed-origin character files (DAZ/Genesis-derived, MetaHuman-derived and SmutBase-derived; exact creator/licence is not established by this measurement). They are used for local measurement only. No mesh, vertex positions, weights, textures, rig, binary data, identifying file or copy of an asset is added to this repository. Do not treat these references as licensed training/template assets. First-party Genny geometry remains the runtime asset; this document records numeric targets only.

## What was measured

Six distinct references were measured: four female (Vicki, Mandy, Nicole, Tina) and two male (James, Jason). Tina has many GLB study exports; they share the same body mesh (`body_lod0_mesh`, 32,334 vertices, same bounds) and were counted once. Other visible hair, clothing, teeth, eyes, accessories and helper meshes were not measured.

| id | sex | measured body object | height (mm) | nonzero shape keys | original non-rest pose bones | genital group names excluded |
|---|---|---|---|---|---|---|
| vicki | female | Base female | 1772.7 | 18 | 1 | 13 |
| mandy | female | Base female | 1777.1 | 20 | 1 | 13 |
| nicole | female | MT_Smart_Body | 1701.7 | 46 | 42 | 68 |
| tina | female | body_lod0_mesh | 1690.3 | 0 | 1 | 0 |
| james | male | James Mesh | 1742.0 | 0 | 14 | 24 |
| jason | male | Jason Duval | 1864.7 | 7 | 4 | 14 |

Shape-key values kept in the file are applied (the character body is not the generic base); all object modifiers are disabled before evaluation, so Armature (original pose), Subdivision, Mask, Displace, Surface Deform, particle and geometry-node modifiers do not contribute. The original pose was not neutral in several files (table); the measurement is the rest pose. The applied stored shape keys include small pose-corrective keys, and the source bodies are heavily morph-modified; these are character definitions, not a sampled population.

## Protocol

- **Tooling.** Blender 5.2.0 LTS headless with `--background --factory-startup --disable-autoexec`; inputs opened read-only and never saved. Script: [measure_reference_forms.py](../../scripts/people/measure_reference_forms.py).
- **Axes and scale.** After Blender/glTF import Z is up. Anterior (+Y) is the direction the toes point, determined from the feet-vs-ankle mean; +X is the character's left (checked from left/right arm vertex-group centroids). Ground is the lowest body vertex; crown is the highest body vertex (Tina's separate `Head` mesh is included for stature and full outline only). Stature H = crown − ground; all body axes are divided by H. Height-band `u` is height above ground / H (0–1).
- **Geometry sampling.** Exact triangle-plane intersections at horizontal heights. 128 height bands for outlines; breast/buttock maps use dx=0.0015 H, du=0.002 H over |x| ≤ 0.24 H. Arm/hand and genital/groin vertex groups are excluded: a triangle is dropped when its **most-excluded vertex** has weight ≥ 0.5 (clavicle/shoulder groups stay with the torso). Genital geometry is excluded like underwear because some SmutBase-derived files otherwise have weighted groin geometry dominating hip girth; counts and examples are in the JSON.
- **Circumferences.** Perimeter of the 2D convex hull of a horizontal slice (tape-tight girth proxy, the same idea as BodyTape/BodyFit). Waist = minimum perimeter in 0.55–0.68 H; hip = maximum perimeter in the band above the crotch; bust/underbust = hull perimeters at the breast apex / fold-proxy heights; thigh/calf/ankle = mean of left/right single-leg hull perimeters in their search bands. Crotch = highest height where the slice closes through the midline gap.
- **Mound definition (breasts and buttocks).** For each lateral column, the front (or back) height profile is smoothed over 9 bins (0.018 H). The highest local maximum in the peak band is chosen; its key col is the higher of the two adjacent valleys. Cells stay in the mound while the raw surface is above `key_col + 0.002 H` (≈3.4 mm at 1.7 m) and between those valleys; prominence = raw surface − key_col. A horizontal chord baseline was tested and rejected: normal ribcage/back convexity then produced broad false mounds across the whole torso. Consequences: `breast_projection_mm` and `buttock_projection_mm` are **vertical bulge amplitudes, not anterior distance from a fitted chest wall**. `breast_volume_proxy_cm3` and `buttock_volume_proxy_cm3` are integrals of that bulge (× dx × du), not water displacement or anatomical volumes.
- **Breast landmarks.** Apex = maximum bulge prominence per side (no nipple vertex/texture landmark exists in the body mesh). Base width/height = lateral/vertical extent of the thresholded mound component; slopes = sagittal secant angles from apex to the upper/lower mound boundary at the apex column (from vertical / downward vertical). The inframammary-fold proxy is the lower boundary of that component. Cleavage gap = minimum horizontal gap between left/right mound edges; cleavage depth = midline anterior surface at mean apex height versus the mean of the two apex surface depths. Left/right values and asymmetries are kept separately.
- **Buttock landmarks.** Posterior bulge map on the back. Width = widest silhouette row spanning the detected glute mounds; apex height, vertical extent, bulge projection, fold-proxy height, cleft depth (mean cheek apex posterior depth minus posterior midline depth at mean apex height), cleft-top proxy and lumbar-plane projection (`buttock_projection_lumbar_mm`) are reported. Genital-weighted triangles are excluded.
- **Outlines.** 128 bands from ground to crown: front-view half-width left/right (body + head, arm-weighted triangles excluded), the same silhouette for the back view (mirrored: back left = front right), and side-view front/back surface extents measured from a coronal plane half-way through the waist slice. All outline lengths are fractions of stature. Arrays are under `measurements.outlines`; the JSON has 6 outline arrays of 128 values each plus mean arrays per sex in `aggregate.<sex>.outline_mean`.

## Per-reference values

### Landmarks and circumferences (mm)
| id | height | shoulder W | chest circ | bust circ | underbust circ | waist circ | hip circ | hip W | upper thigh circ | calf circ | waist/hip circ | crotch/H |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vicki | 1772.7 | 340.6 | 921.2 | 923.5 | 696.0 | 614.9 | 987.3 | 366.5 | 611.7 | 381.0 | 0.62 | 0.52 |
| mandy | 1777.1 | 340.1 | 979.9 | 988.7 | 726.2 | 642.2 | 1088.4 | 409.1 | 682.6 | 410.0 | 0.59 | 0.51 |
| nicole | 1701.7 | 335.9 | 939.7 | 955.2 | 703.7 | 630.6 | 1040.9 | 374.9 | 620.1 | 343.2 | 0.61 | 0.49 |
| tina | 1690.3 | 289.0 | 734.3 | 731.7 | 563.5 | 448.0 | 906.6 | 337.2 | 543.0 | 309.4 | 0.49 | 0.51 |
| james | 1742.0 | 374.2 | 823.6 | 928.6 | 793.3 | 736.4 | 910.5 | 335.4 | 520.3 | 376.1 | 0.81 | 0.49 |
| jason | 1864.7 | 393.4 | 1049.2 | 1172.2 | 1124.0 | 888.1 | 1027.0 | 366.6 | 645.9 | 488.9 | 0.86 | 0.49 |

### Breast measurements
| id | apex h | bulge proj | base W | base H | volume proxy (cm³) | area proxy (cm²) | inter-apex | cleavage gap | cleavage depth | upper slope° | lower slope° | IMF-proxy h | fold below apex | vol asym % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vicki | 1320.7 | 92.2 | 105.1 | 180.8 | 387.9 | 131.7 | 236.6 | 61.2 | 15.4 | 45.9 | 42.8 | 1228.5 | 92.2 | -2.2 |
| mandy | 1323.9 | 117.5 | 122.6 | 177.7 | 538.5 | 138.2 | 242.6 | 50.6 | 39.0 | 51.7 | 50.8 | 1238.6 | 85.3 | 5.7 |
| nicole | 1267.8 | 134.8 | 127.6 | 187.2 | 522.5 | 118.7 | 237.4 | 23.0 | 53.1 | 50.2 | 60.2 | 1192.9 | 74.9 | -1.4 |
| tina | 1264.3 | 95.8 | 101.4 | 158.9 | 374.4 | 123.9 | 185.0 | 2.5 | 17.1 | 40.3 | 61.2 | 1215.3 | 49.0 | 1.3 |
| james | 1313.5 | 41.9 | 52.2 | 205.6 | 115.1 | 63.2 | 250.9 | 182.9 | -38.5 | 20.8 | 19.9 | 1212.5 | 101.0 | -58.7 |
| jason | 1404.2 | 49.4 | 106.3 | 145.4 | 219.7 | 101.5 | 307.7 | 100.7 | -23.2 | 22.8 | 49.6 | 1368.7 | 35.4 | 89.4 |

Male breast numbers are shown for completeness but are **not breast measurements** — they are pectoral/chest contours; the JSON sets their breast confidence to `low` and warns against breast fitting. Female breast confidence is `medium` (geometric proxies, not clinical landmarks); see JSON for per-side apexes and left/right asymmetries.

### Buttock measurements
| id | width | apex h | vert. extent | bulge proj | lumbar ref proj | fold-proxy h | fold below apex | cleft depth | cleft-top h | volume proxy (cm³) | vol asym % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| vicki | 395.5 | 937.8 | 400.6 | 81.2 | 52.4 | 725.1 | 212.7 | 30.3 | 1132.8 | 1092.2 | 0.0 |
| mandy | 434.8 | 933.0 | 412.3 | 88.5 | 63.6 | 716.2 | 216.8 | 39.0 | 1135.5 | 1253.6 | -0.0 |
| nicole | 381.2 | 900.2 | 262.1 | 79.0 | 67.7 | 808.3 | 91.9 | 32.0 | 1087.4 | 1502.4 | -16.0 |
| tina | 349.9 | 904.3 | 361.7 | 74.6 | 46.7 | 708.2 | 196.1 | 21.7 | 998.9 | 1032.7 | 2.5 |
| james | 352.1 | 923.2 | 226.5 | 41.0 | 18.0 | 820.5 | 102.8 | 30.1 | 998.2 | 407.6 | -0.8 |
| jason | 409.2 | 964.1 | 223.8 | 51.5 | 19.3 | 874.6 | 89.5 | 42.1 | 1191.6 | 700.1 | -3.4 |

## Sex-separated aggregate ranges (sample = these references, not a population)

| Metric (unit) | Female: mean, median, min–max (n=4) | Male: mean, median, min–max (n=2) |
|---|---|---|
| height_mm (mm) | 1735.5 / 1737.2 / 1690.3–1777.1 | 1803.3 / 1803.3 / 1742.0–1864.7 |
| shoulder_width_mm (mm) | 326.4 / 338.0 / 289.0–340.6 | 383.8 / 383.8 / 374.2–393.4 |
| chest_circumference_mm (mm) | 893.8 / 930.5 / 734.3–979.9 | 936.4 / 936.4 / 823.6–1049.2 |
| waist_circumference_mm (mm) | 583.9 / 622.8 / 448.0–642.2 | 812.2 / 812.2 / 736.4–888.1 |
| waist_to_hip_circumference_ratio (ratio) | 0.5782 / 0.5979 / 0.4941–0.6228 | 0.8367 / 0.8367 / 0.8087–0.8648 |
| hip_circumference_mm (mm) | 1005.8 / 1014.1 / 906.6–1088.4 | 968.8 / 968.8 / 910.5–1027.0 |
| hip_width_mm (mm) | 371.9 / 370.7 / 337.2–409.1 | 351.0 / 351.0 / 335.4–366.6 |
| upper_thigh_circumference_mm (mm) | 614.4 / 615.9 / 543.0–682.6 | 583.1 / 583.1 / 520.3–645.9 |
| calf_circumference_mm (mm) | 360.9 / 362.1 / 309.4–410.0 | 432.5 / 432.5 / 376.1–488.9 |
| crotch_height_fraction (ratio) | 0.5080 / 0.5110 / 0.4940–0.5160 | 0.4900 / 0.4900 / 0.4860–0.4940 |
| breast_apex_height_mm (mm) | 1294.2 / 1294.2 / 1264.3–1323.9 | 1358.8 / 1358.8 / 1313.5–1404.2 |
| breast_base_width_mm (mm) | 114.2 / 113.8 / 101.4–127.6 | 79.2 / 79.2 / 52.2–106.3 |
| breast_base_height_mm (mm) | 176.2 / 179.2 / 158.9–187.2 | 175.5 / 175.5 / 145.4–205.6 |
| breast_projection_mm (mm) | 110.1 / 106.7 / 92.2–134.8 | 45.6 / 45.6 / 41.9–49.4 |
| breast_volume_proxy_cm3 (cm3) | 455.8 / 455.2 / 374.4–538.5 | 167.4 / 167.4 / 115.1–219.7 |
| breast_area_proxy_cm2 (cm2) | 128.1 / 127.8 / 118.7–138.2 | 82.3 / 82.3 / 63.2–101.5 |
| inter_apex_spacing_mm (mm) | 225.4 / 237.0 / 185.0–242.6 | 279.3 / 279.3 / 250.9–307.7 |
| cleavage_gap_min_mm (mm) | 34.3 / 36.8 / 2.5–61.2 | 141.8 / 141.8 / 100.7–182.9 |
| cleavage_depth_at_apex_mm (mm) | 31.1 / 28.1 / 15.4–53.1 | -30.9 / -30.9 / -38.5–-23.2 |
| breast_upper_slope_deg (deg) | 47.0 / 48.0 / 40.3–51.7 | 21.8 / 21.8 / 20.8–22.8 |
| breast_lower_slope_deg (deg) | 53.8 / 55.5 / 42.8–61.2 | 34.8 / 34.8 / 19.9–49.6 |
| inframammary_fold_height_mm (mm) | 1218.8 / 1221.9 / 1192.9–1238.6 | 1290.6 / 1290.6 / 1212.5–1368.7 |
| inframammary_fold_below_apex_mm (mm) | 75.3 / 80.1 / 49.0–92.2 | 68.2 / 68.2 / 35.4–101.0 |
| buttock_width_mm (mm) | 390.4 / 388.4 / 349.9–434.8 | 380.6 / 380.6 / 352.1–409.2 |
| buttock_apex_height_mm (mm) | 918.8 / 918.6 / 900.2–937.8 | 943.6 / 943.6 / 923.2–964.1 |
| buttock_vertical_extent_mm (mm) | 359.2 / 381.1 / 262.1–412.3 | 225.2 / 225.2 / 223.8–226.5 |
| buttock_projection_mm (mm) | 80.8 / 80.1 / 74.6–88.5 | 46.2 / 46.2 / 41.0–51.5 |
| gluteal_fold_height_mm (mm) | 739.5 / 720.6 / 708.2–808.3 | 847.5 / 847.5 / 820.5–874.6 |
| gluteal_fold_below_apex_mm (mm) | 179.4 / 204.4 / 91.9–216.8 | 96.2 / 96.2 / 89.5–102.8 |
| gluteal_cleft_depth_mm (mm) | 30.8 / 31.1 / 21.7–39.0 | 36.1 / 36.1 / 30.1–42.1 |
| buttock_volume_proxy_cm3 (cm3) | 1220.2 / 1172.9 / 1032.7–1502.4 | 553.9 / 553.9 / 407.6–700.1 |
| breast_volume_asymmetry_pct (pct) | 0.8 / -0.1 / -2.2–5.7 | 15.3 / 15.3 / -58.7–89.4 |
| buttock_volume_asymmetry_pct (pct) | -3.4 / 0.0 / -16.0–2.5 | -2.1 / -2.1 / -3.4–-0.8 |

Headline: female mean height 1735.5 mm (1690.3–1777.1); mean waist/hip circumference ratio 0.578 (0.494–0.623); mean breast bulge projection 110.1 mm (92.2–134.8), volume proxy 455.8 cm³ (374.4–538.5), apex height 1294.2 mm, base width 114.2 mm, base height 176.2 mm, inter-apex 225.4 mm, cleavage gap 34.3 mm, cleavage depth 31.2 mm, upper slope 47.0°, lower slope 53.8°, IMF-proxy height 1218.8 mm; buttock width 390.4 mm, apex height 918.8 mm, bulge projection 80.8 mm, fold-proxy height 739.5 mm, cleft depth 30.8 mm, volume proxy 1220.2 cm³. These are four stylised character bodies, not population norms.

## Reliability and limitations

- **High confidence** — 128-band outlines (body + measured head; no hair/clothes), height, shape-key/pose provenance. Arm/hand-weighted triangles are removed by group weights, not by pose guessing. Shoulder silhouette is an interior-breadth proxy: it deliberately excludes the deltoid/arm, so it is not a clinical biacromial width and can be narrower than a clothing measurement (especially Tina).
- **Medium confidence** — all circumference/torso landmarks and buttock fields (data-driven search bands, convex-hull tape proxy, geometric fold/apex definitions). Tina's waist/hip girth is **low confidence**: the measured rest shape is extremely hourglass (waist width ≈154 mm, waist/hip ≈0.49) and her GLB body has no shape keys. This appears to be the source body, not an extraction failure, but should not be a fitting goal without review. Female breast fields are medium-confidence proxies: no nipple/IMF crease labels exist; apex/fold/slope are geometric. Volume/area are bulge integrals, not anatomical. Comparisons across references are affected by different stored pose-corrective shape keys and by skinning only being represented by rest shape keys.
- **Low / do not use for fitting** — male breast fields (pectoral contours; do not treat as breast shape), any metric with `null`, and asymmetry/one-side values in the JSON. The male sample is only two people (different assets, 1.74 m and 1.86 m tall), so male ranges/medians are anecdotal. Female asymmetry means: breast volume difference mean +0.85% (range −2.2%…+5.7%); buttock volume −3.4% (range −16.0%…+2.5%) — inspect per-side values before adding asymmetry to a fit.
- **Missing/occluded** — hair/clothes/accessories were never measured (body mesh used; some files had a separate head or hidden body proxies). No missing height or core landmarks; a `null` value means the metric is absent by construction (e.g. breast values when no mound crosses the threshold). A few references have original non-rest poses (up to 42 bones); all modifiers were disabled, which neutralises the armature but leaves stored pose-corrective shape keys. Clothing/hair alterations (e.g. fabric compression) and undergarment occlusion were not measured. Ground is bare-body ground, not shoe sole.
- **Sampling** — n=4 female, n=2 male, only one asset per named person, and Vicki/Mandy share the same 17,801-vertex `Base female` base mesh (different body shape keys). Do not treat the aggregate as population statistics or as independent samples.
- **Provenance** — see SHA-256, relative filename, body object, modifier list, active shape key names/values and excluded group names in each reference's `source` block of the JSON. Local roots are not stored.

## How a fitting agent should consume this

- **Targets.** Use `references[*].measurements.summary` (all values are mm/cm²/cm³/deg/pct/ratio, with definitions in the JSON `definitions.summary_metrics`) or `aggregate.<sex>.metrics.{min,max,mean,median,n}`. Prefer the female entries for female Genny bodies and male only for male; skip every metric whose `confidence` group is `low` or whose per-reference value is null. Do not pool across sexes.
- **Scale.** Use `*_fraction` values plus the outline arrays for scale-free matching; for an absolute target, multiply normalized values by the target person's stature or use the mm values at the same height.
- **Shape, not just tape.** Fit the `outline` arrays (u and 6 × 128 normalized arrays; left/right half widths and front/back side-view extents) as an additional silhouette/contour loss alongside the landmark summary. `aggregate.<sex>.outline_mean` gives the mean curve; per-reference arrays keep shape variation.
- **Where it maps to Genny today.** Master `BodyArea` has 19 sliders including `Bust`, `BustLift`, `Buttocks`, `ButtockLift`, `Waist`, `Hips`, `Ribcage`, `Thighs`, `Calves`, `ShoulderWidth`; there is no dedicated cleavage, slope, breast base or gluteal cleft slider yet. Use these measurements as new fitting loss terms/targets; do not paste them into `BodyTape` fields because BodyTape uses different reference points (e.g. Bust = apex vs breastbone; Buttocks = posterior offset from hip joint). Re-measure Genny bodies with the same protocol before comparing, or treat as relative shape targets. Asymmetry can be added as per-side offsets from `breast.sides` / `buttocks.sides`; the female references are mostly near-symmetric for breasts.
- **What not to use.** Male breast block; Tina waist/hip as a target without review; `breast_projection_mm` / `buttock_projection_mm` as literal "distance from chest wall" (they are vertical bulge amplitudes); volumes as anatomical volumes; aggregate as population norms. The current codebase was not modified by this work.

## Reproduce and validate

```sh
cd /path/to/fp-engine
/Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup --disable-autoexec \
  --python scripts/people/measure_reference_forms.py -- \
  --root "$HOME/Projects/persona/metahuman" \
  --out docs/people/reference-form-measurements.json

/Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup --disable-autoexec \
  --python scripts/people/measure_reference_forms.py -- \
  --validate docs/people/reference-form-measurements.json
```

`--only vicki,mandy` measures a subset (the aggregate is then a partial subset; the script warns). The script does not write assets; it hashes each input file and records its relative name, selection, shape-key state and modifiers inside the JSON. The checked-in JSON was generated by the script on 2026-12-22 and passed its schema/finiteness/range validation; the Blender/glTF importer dependency means the JSON is the cached result for viewers without the local assets.
