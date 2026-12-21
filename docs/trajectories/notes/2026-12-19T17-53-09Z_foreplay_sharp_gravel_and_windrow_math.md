# 2026-12-19T17-53-09Z_foreplay_sharp_gravel_and_windrow_math

- **Timestamp:** `2026-12-19T17:53:09Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `foreplay-procedural-road-geometry`
- **Verifier:** `PASS` via `python3 -B /var/folders/fx/0czznwbs2j73wwbmbgzxktx40000gn/T/fp-road-shape-check.ljERaAZcvo && python3 -B -m unittest discover -s scripts/review -p test_review.py && git diff --check -- docs/design/foreplay-road-corridors.md docs/design/foreplay-road-corridor-references` (repaired=False)

## Task
Compare another team's current Oxide road with the supplied sharp-gravel road concept and design Foreplay math for realistic mounds, angular gravel and slope-dependent augmentation.

## Context
Foreplay design research, with active Oxide road development owned by another team. User supplied a prototype image and a grayscale target.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Tie the plan to capabilities confirmed in the working-tree implementation and to visible differences in the references.
**Action:**
```
Read Oxide terrain_detail.rs, mrsdaisy_road.rs and the canonical Foreplay road plan. Check both supplied PNGs with sips and cmp.
```
**Observation:**
```
Oxide uses 12.5 cm local support triangles, shared seeded deposition for relief and placement, and tilted seven-corner chips. The grayscale target is already present byte-for-byte. Add only the latest prototype image.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Use bounded geometry for windrow form, mass transfer for accumulation, and fracturing for aggregate shape.
**Action:**
```
Consult FHWA gravel gradation, terrain talus literature and Bridson sampling. Extend docs/design/foreplay-road-corridors.md with asymmetric crest equations, slope-conditioned mobile mass transfer, seeded fracture shapes, size-wise coverage and the Timber Camp comparison.
```
**Observation:**
```
The design assigns Gaussian fields to continuous weights and deposition envelopes, crest and toe breaks to mesh and contact geometry, and grain-scale facets to rock meshes or the MatSynth residual.
```

### Turn 3
**Action:**
```
python3 -B /var/folders/fx/0czznwbs2j73wwbmbgzxktx40000gn/T/fp-road-shape-check.ljERaAZcvo; python3 -B -m unittest discover -s scripts/review -p test_review.py; git diff --check -- docs/design/foreplay-road-corridors.md docs/design/foreplay-road-corridor-references
```
**Observation:**
```
34 local targets and both byte-identical paired references resolve in Project Review. Three windrow fixtures matched area and angles. A closed 1D talus probe conserved mass, attained the 30-degree fixture slope limit, and respected locked bed and mobile donor caps. Four review tests passed and diff check was clean.
```

## Verifier Notes
Analytic fixture and indexing verification. Installed scene geometry, two-dimensional runoff and driving remain the comparison outlined in the plan.
