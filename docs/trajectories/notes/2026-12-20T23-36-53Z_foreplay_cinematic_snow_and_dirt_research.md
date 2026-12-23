# 2026-12-20T23-36-53Z_foreplay_cinematic_snow_and_dirt_research

- **Timestamp:** `2026-12-20T23:36:53Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `foreplay-terrain-physics-and-rendering`
- **Verifier:** `PASS` via `python3 /tmp/foreplay-snow-physics-probe.py; uv run --offline --with matplotlib python /tmp/foreplay_snow_audit_plot.py; python3 /tmp/verify_foreplay_cinematic_snow_report.py; git diff --check` (repaired=False)

## Task
Fan out research on how Houdini, material physics and rendering approximations can improve live snow and dirt for Rainline, building on the linked road-tool review and previous research.

## Context
Foreplay Rainline on Apple M5 Metal. The archive includes the active terrain contact field, boot and slide replays, a bonded slab, a review HTML page and a prior SideFX comparison.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Ground the proposals in the earlier evidence and split the research by physics, optics and production workflow.
**Action:**
```
Read docs/design/foreplay-road-tool-review.html#snow-realism, snow-realism-research.md, and the native receipt and CSV. Inspect live drive, seasonal snowpack, projection and shadow code. Review primary SideFX project documents and research papers with three sub-agents.
```
**Observation:**
```
The existing 601 query changes traction on snow while the stamp path discards snow-covered and low-chassis-speed contacts. Fine terrain rebuild is synchronous. The broad shadow map spans 114 × 144 m at 2048² with a 75 mm normal offset. Historical capture recorded 538.303 ms for one debug fine terrain rebuild. This is distinct from a release-frame timing result.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Test contact scheduling and shadow sampling separately before treating either as a rendering or parameter problem.
**Action:**
```
Run python3 /tmp/foreplay-snow-physics-probe.py and uv run --offline --with matplotlib python /tmp/foreplay_snow_audit_plot.py. Recompute the wall-shadow estimate from the existing measured boot-cut sample and source map constants.
```
**Observation:**
```
Verified 2,385 dry CSV probes, 857 nonzero signed heights. Identical illustrative load and total slip split into 1, 2, 6, 12 and 36 calls gave 131.654, 140.5425, 174.5181, 221.0233 and 363.306 kg/m³. One fitted normalized example stayed at 131.654. Vertical wall proxy gave 24.48 mm at 46°, or 3.13 texels in a proposed 4 m / 512 local depth map.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Put contact ownership, depth-scale visibility and time budgets before increasing particle count. Keep the 3D simulation reference small and use runtime solids and optical powder for different roles.
**Action:**
```
Write docs/design/rainline-cinematic-snow-and-dirt.md, publish the boot and compaction chart, and link both in the snow section of the existing review. Run python3 /tmp/verify_foreplay_cinematic_snow_report.py and git diff --check.
```
**Observation:**
```
The verifier passed for the review anchor, 15 local report references, 33 distinct external references, audited source constants, all 12 experiments, and the 1682 × 819 chart. Proposed gates cover cold persistence, mass, cross-tick repeatability, optical reference images and incremental release performance.
```

## Verifier Notes
Verification covers the existing evidence, synthetic arithmetic and research artifacts. Solver replacement, matched Houdini fixture, scene changes and release timings remain proposed.
