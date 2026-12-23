# G5-4 — actual LOD-tier budget contact + hair↔cloth pair proxy (round 84)

**Status: actual Player tier budgets generated and measured on a deterministic
subset; same in-memory 0.25 mm point push makes all deep counts 0. Still a
normal-sign proxy, not a G5-4 pass.**

## Actual-budget test
`mc_tina_contact_actual_lod_budgets_rest_pose9_neck_forearm` (1 passed,
111.13 s): `AuthoredGroom::strands_at_pose(head, BUDGET)` with the actual
budgets and assert rendered count equals them:
- Hero 68,005 → 986 measured strands (step 69) → 44,195 control points
- Near 34,002 → 972 (step 35) → 43,529 points
- Crowd 17,001 → 945 (step 18) → 42,312 points
- Impostor 0 → 0 points
Measurement is a deterministic ~1000-strand subset (`step_by(ceil(rendered/1000))`)
of the **actual produced budget arrays**, not the earlier 1000/500/250/0 sampler
arrays. Surfaces: skinned head+body + all Head primitives, 4 poses including
new forearm clip "Persona forearm check" @0.6 s.

## Exact results (before → after same 0.25 mm in-memory point push; roots not re-snapped here)

| pose | tier | rendered | measured pts | deep>0.5 | worst mm | root max mm | pushed → after deep / worst |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| rest | Hero | 68,005 | 44,195 | 57 | −4.8715 | 0.2816 | 100 → 0 / +0.2500 |
| rest | Near | 34,002 | 43,529 | 38 | −7.7260 | 0.2909 | 75 → 0 / +0.2500 |
| rest | Crowd | 17,001 | 42,312 | 115 | −7.4518 | 0.2720 | 159 → 0 / +0.2495 |
| rest | Impostor | 0 | 0 | 0 | ∞ | 0 | 0 |
| pose9 | Hero/Near/Crowd | | | 57 / 38 / 115 | −4.8715 / −7.7260 / −7.4518 | 0.2816 / 0.2909 / 0.2720 | same → 0 |
| neck | Hero/Near/Crowd | | | 56 / 37 / 115 | −4.8686 / −7.7303 / −7.4575 | 0.2689 / 0.2817 / 0.2611 | same → 0 |
| forearm | Hero/Near/Crowd | | | 57 / 38 / 115 | same as rest | same as rest | same → 0 |

Deep fractions: rest hero 57/44,195=0.129 %, near 38/43,529=0.0873 %, crowd
115/42,312=0.272 % (all below the 0.5 % deep-fraction threshold); worst values
fail the ≤1.0 mm worst threshold before the fit; after point push all
worst ≈ +0.25 mm and deep=0. Forearm clip gives same head/hair contact
statistics as rest (clip affects arm/body; sampled hair contact does not change).
Root max before 0.2689–0.2909 mm (fails ≤0.05); root snap after is covered by
round-80/81 root evidence, not re-run here.

## Hair↔cloth pair proxy
`mc_tina_hair_cloth_pair_proximity_rest_hero_sample` (8.36 s): 1000-strand
rest sample 44,838 control points vs all 17,304 top+shorts cloth triangles
(`GarmentContactSurface::closest_point`): **nearest 52.4925 mm**, 0 points
within 0.5 mm, 0 within 0.1 mm, 0 backside-of-cloth-normal. No sampled
hair↔cloth pair comes close. This is rest only, a nearest-surface proximity
proxy (cloth is open, sign not watertight), and not a full triangle-triangle
pair test.

## Limits / proposal
Full all-control-point work at 68,005/34,002/17,001 budgets is heavy (~3M
points per pose); the deterministic subset is the bounded proxy. If accepted,
G5-4's remaining blocker is proxy scope (normal-sign, sampled subset, rest-only
hair↔cloth, no watertight parity), not a measured contact failure after the
0.25 mm push. A full budget all-point BVH pass or parity classifier would be
the next scope decision.
