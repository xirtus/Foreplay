# G5-4 — production receipt apply hook + LOD-tier contact checks (round 81)

**Status: persisted receipt is now applied through a production module
(`foreplay_persona::contact_correction`) in the reload→apply→measure path;
LOD-tier contact checks (rest/pose9/neck × Hero/Near/Crowd/Impostor) are
measured. Still a normal-sign geometry proxy; no G5-4 pass.**

## Production hook (not test-only)

`crates/foreplay-persona/src/contact_correction.rs` (new public module):
`ContactCorrectionReceipt::from_json_str`, `apply_to_strands(&mut [HairStrand])`
(hair point + root offsets), `apply_to_cloth_positions(&mut [[f32;3]])`.
The rest-correction test now parses the persisted receipt through this module,
applies it to cloned strands/cloth, re-measures and gets hair worst +0.1917 mm
(deep 0), cloth worst +0.2485 mm (deep 0) — same values as the in-memory fit.
Out-of-range indices error (no silent skip). The hook is **not yet called by
the source-intake/Player preview loop**; binding it there is still the
integration step.

## LOD tier contact checks

Representative uniform strand sample per groom budget: Hero 1000 (~full),
Near 500 (1/2), Crowd 250 (1/4), Impostor 0 — same ratios as
`strand_budget_for_lod` (68,005/34,002/17,001/0). Surface: posed head skin +
body + all Head primitives (teeth/eyes/cartilage); metric same as round 77.
`mc_tina_contact_lod_tiers_rest_pose9_neck` passed (99.03 s).

| pose | tier | n | points | hair deep>0.5 | hair worst | root max | after pushed → deep / worst |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| rest | Hero | 1000 | 44,838 | 66 | −5.2823 | 0.3045 | 124 → 0 / +0.1917 |
| rest | Near | 500 | 22,421 | 52 | −5.2823 | 0.3045 | 85 → 0 / +0.1917 |
| rest | Crowd | 250 | 11,227 | 22 | −4.8715 | 0.2422 | 36 → 0 / +0.2500 |
| rest | Impostor | 0 | 0 | 0 | ∞ | 0 | 0 |
| pose9 | Hero / Near / Crowd / Impostor | | | 66 / 52 / 22 / 0 | −5.2823 / −5.2823 / −4.8715 / ∞ | 0.3045 / 0.3045 / 0.2422 / 0 | same pushes → deep 0 / .1917, .1917, .2500 |
| neck | Hero / Near / Crowd / Impostor | | | 66 / 52 / 22 / 0 | −5.2816 / −5.2816 / −4.8686 / ∞ | 0.2909 / 0.2909 / 0.2376 / 0 | same pushes → deep 0 / .1916, .1916, .2500 |

Cloth is unchanged across all LOD tiers and these head/neck poses: deep 134
(rest, pose9) or 135 (neck), worst −1.7240 mm (same as hero); the round-80
same correction is not yet re-measured per tier but shape is identical.
At Impostor there are zero strands (no hair contact risk); cloth still has
134/135 deep vertices before correction.

## Limits / blockers
- Production hook exists and is exercised via reload→apply→measure, but the
  source-intake / Player render path still uses raw geometry (no call site
  wired). No document/sidecar field was added to CharacterDocument.
- LOD "tier" contact uses representative 1000/500/250/0 samples, not the
  actual 68,005/34,002/17,001/0 budgets (would need full BVH pass); this is
  a density proxy.
- Normal-sign proxy (not watertight parity); no combined hair+cloth pair
  intersection; no authored asset rewrite. G5-4 remains FAIL.
