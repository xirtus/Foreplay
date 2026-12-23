# G5-4 — contact correction fit (round 78, rest-pose geometry proxy)

**Status: in-memory contact correction passes the same round-77 predeclared
contract. Still rest-pose geometry proxy only — NOT a G5-4 pass, no pose or
LOD validation.**

## Fit (not a tolerance change)
Same contract (`G5-4-tolerance-contract-round77.json`) unchanged. Applied
in-memory to the round-77 sample (100 evenly sampled strands / 4,515 control
points; all 11,216 top+shorts vertices), with **0.25 mm outward margin**:

- roots: snap each root to the nearest head/body surface point (max before
  0.1801 mm);
- hair control points: if surface-side signed distance < +0.25 mm, push along
  the nearest triangle normal by (0.25 − signed);
- cloth vertices: same push to +0.25 mm along closest normal.

## Before → after (same surface, same metric)

| metric | before (R77) | after fit | predeclared tolerance | after verdict |
| --- | ---: | ---: | ---: | --- |
| hair points behind | 5 / 4,515 | — | — | — |
| hair deeper than 0.5 mm | 3 (0.0664 %) | **0** | ≤0.5 % | PASS |
| worst hair | −1.0257 mm | **+0.2500 mm** | ≤1.0 mm depth | PASS |
| root anchor max dev | 0.1801 mm | **0.0001 mm** | ≤0.05 mm | PASS |
| cloth deeper than 0.5 mm | 134 (1.195 %) | **0** | ≤0.5 % | PASS |
| worst cloth | −1.7240 mm | **+0.2488 mm** | ≤1.0 mm depth | PASS |

Fit cost: **10 hair control points** pushed (0.222 % of 4,515), max push
**1.2757 mm**; **459 cloth vertices** pushed (4.092 % of 11,216), max push
**1.9740 mm**; 100/100 roots snapped (max 0.1801 mm). All corrections are
in-memory; the authored groom/sidecar and GLB files were not rewritten.

`crates/foreplay-editor/src/hair_contact_probe.rs` test
`mc_tina_rest_pose_contact_correction_fit_passes_same_contract` passes;
`cargo test -p foreplay-editor --lib hair_contact_probe` → **2 passed, 0
failed** (273 filtered) in 24.22 s.

## Limits (unchanged)
- Rest pose, raw accessor positions (no skinning/morph); normal-sign proxy,
  not watertight parity; surface excludes eyes/teeth/cartilage.
- No posed or LOD recheck; no combined hair+cloth pair intersection; no
  attachment stability over pose changes. No authored asset is changed by
  this in-memory fit.
- G5-4 remains FAIL.
