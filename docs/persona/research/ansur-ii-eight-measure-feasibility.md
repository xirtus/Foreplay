# A3 eight-name held-out measurement feasibility (round 21)

**Question:** can the A3 protocol's 8 held-out names (neck, thigh, calf,
biceps, forearm, wrist, knee, elbow) be measured on the current ANSUR II CSV +
MHR skin with the current landmark operators, and can the A3 thresholds be
met with the current data?

**Answer: no.** Three names have proxy operators (thigh, calf, wrist), and all
three still fail the median ≤3 % / P90 ≤6 % thresholds after round-21 refit.
The other five cannot be formed from the current public columns/MHR shape
without an additional definition or pose capability.

## Name-by-name feasibility

| A3 name | ANSUR II column / definition | MHR operator? | Status |
| --- | --- | --- | --- |
| neck | `neckcircumference` at infrathyroid (Adam's apple) level; **no infrathyroid height column** | no anchored plane; joint/neck scan not matched | blocked: height/landmark anchor missing |
| thigh | `thighcircumference` at gluteal furrow; **no gluteal-furrow height column** | proxy: max separate-leg loop scan from knee to crotch | proxy only, implemented (round 19) |
| calf | `calfcircumference` maximum horizontal circumference | max horizontal leg-loop scan over 24 levels between ankle and knee heights | implemented proxy (round 19) |
| biceps | `bicepscircumferenceflexed`: elbow 90°, fist clenched, max effort | MHR here rest pose only; no flexed-pose operator | blocked: pose |
| forearm | `forearmcircumferenceflexed`: elbow 90°, fist clenched | rest pose only | blocked: pose |
| wrist | `wristcircumference` perpendicular to forearm at stylion | plane through `r_wrist` joint, normal=lowarm→wrist axis, nearest loop | implemented proxy (round 19); stylion point not identified |
| knee | **no knee circumference column** in ANSUR II public CSV; knee heights exist | not defined | blocked: dataset gap |
| elbow | **no elbow circumference column**; elbowrestheight exists | not defined | blocked: dataset gap |

Additional shoulder notes (outside the 8-name gate):

- ANSUR has `biacromialbreadth` (acromion tips) and `bideltoidbreadth`
  (deltoid margins); MHR has no acromion/deltoid surface landmark. Round-19
  used shoulder joint span only as a descriptive, non-gate comparator.
- `acromionradialelength` / `radialestylionlength` were compared only to MHR
  joint-origin lengths in round 19 — not a like-for-like surface measure.
  A quick ridge screen adding shoulder and arm-length features in round 21
  improved training CV but did not improve n=40 heldout results.
- Exact surface landmark points, posture/respiration/tape compression, and
  the hand-on-hips compressed chest-breadth protocol remain unresolved.

## Current error levels on the 3 proxies (round-21 refit, n=40)

| name | median abs | median rel% | P90 rel% | gate? |
| --- | ---: | ---: | ---: | --- |
| thigh | 2.686 cm | 4.6 % | 9.0 % | fail |
| calf | 1.716 cm | 4.6 % | 10.6 % | fail |
| wrist | 1.827 cm | 11.2 % | 21.4 % | fail |

Round-20 direct ridge gives the same picture: the best new-circumference
median is thigh 3.7 %, best P90 calf 12.8 %; none meets the gate. Width/depth
fields (not part of the 8 names) also fail: no median ≤3 % (waist breadth was
the only 2.5–2.7 % median pass) and no P90 ≤6 %.

## What is exactly missing for A3

1. **Five names are not measurable as specified**: flexed-pose biceps/forearm
   (need an MHR pose operator or different definition), knee and elbow
   circumference (no ANSUR column), neck (no infrathyroid height anchor).
2. **Even the 3 available proxies fail** (median 4.6–11.2 %, P90 9–21 %).
   Closing that needs better operators/landmarks and likely more input
   measurements or data, not just a stronger prior: round-21 learned-prior
   refit matched the per-subject baseline (2.482 vs 2.451 cm width/depth) but
   did not improve its P90 relative errors.
3. **Input protocol mismatch**: A3 names 6 input measures
   (stature, chest, waist, hip, shoulder, arm length); this work used only 4
   (stature, chest, waist, hip). We screened shoulder/arm-length ridge inputs
   using ANSUR values and saw no heldout gain; no matched MHR shoulder
   surface operator exists.
4. **Definition mismatch in the measurable proxies**: no exact omphalion,
   chest point anterior, buttock point, stylion or gluteal-furrow surface
   vertex; breathing/posture/tape compression not modelled; chest breadth is
   the worst field (compressed at maximum inspiration).

## Consequence

With the current data and operator, the full 8-name A3 gate **cannot be
passed** — not just because errors are above threshold, but because 5 of 8
required measurements are undefined/blocked. A valid next step needs either a
dataset containing knee/elbow circumferences (or an explicitly revised gate),
an MHR flexed-pose operator, a neck-height anchor, and shoulder surface
landmarks. No threshold was loosened or silently replaced.
