# G7-2 acceptance attempt — round 57 (predeclared contract, conservative budget ladder)

**Status: FAIL / not a G7-2 PASS.** A machine-readable tolerance contract was
written first (`docs/persona/gates/G7-2-tolerance-contract-round57.json`;
thresholds IoU≥.99, gap ≤2×2, hole ≤.05%, outside-hair delta ≤8/255, pop
cluster ≤2×2). Then a conservative full-body budget ladder was captured and
measured. Also an IMPORTANT blocker: the captures are the Studio 512²
full-body preview (declared scaled target, FOV 35), **not** the actual Player
1280×720/FOV60 camera after look_at — the lead clarified that is required.

## Captures (Studio preview, full-body framing, front, 512², subdiv2)

`port_mounts/persona-g7-2-tiers-round57/`: hero 68005, near 60000, crowd
50000, impostor 40000, baseline 0. All exit 0. Logs: curves/segments:
hero 6,094,372; near 5,377,016; crowd 4,480,838; impostor 3,584,718.
Segment bytes 585,059,712 / 516,193,536 / 430,160,448 / 344,132,928.

Mask classifier: non-background = not(B>R+4 and luma<75) (corner-difference
was invalid because the background is a gradient). Hero character bbox height
468 px. Projection (contract): shipping projected height px =
1.690251/(2·d·tan30°)·720 → 6 m 176 px (eval 192²), 18 m 59 px (64²), 45 m
23 px (26²); mask scaled to that size.

## Measured at the boundary (adjacent tiers, scaled)

| boundary | eval size | silhouette IoU | symdiff | gap comps | new interior hole | boundary changed>2 largest comp | outside-hair max δ (count>8) |
| --- | ---: | ---: | ---: | --- | ---: | --- | --- |
| Hero→Near @6 m | 192² | 1.0 | 0 | 0 | 1 px = 0.0238% (1×1) | 43 px; largest 19 px bbox 8×6 | 12 (1) |
| Near→Crowd @18 m | 64² | 1.0 | 0 | 0 | 6 px = 1.1719% (2×3) | 8 px; largest 5 px bbox 3×3 | 14 (3) |
| Crowd→Impostor @45 m | 26² | 1.0 | 0 | 0 | 0 | 2 px bbox 2×1 | 15 (5) |

Applied verdict vs predeclared thresholds: full-character silhouette IoU
passes 1.0 ≥ .99 at all boundaries; gaps 0; hole passes at 6 m (0.0238% ≤
0.05%) but FAILS at 18 m (1.1719%); boundary pop cluster FAILS at 6 m
(8×6 > 2×2) and 18 m (3×3 > 2×2), passes 45 m; outside-hair ≤8/255 FAILS all
three boundaries (max 12/14/15, counts 1/3/5). Some few-px signals may be
mask-classifier/AA artefacts, but they are measured against a predeclared
contract and cannot be tuned away post hoc.

Tier boundary assignment (existing code evidence): `select_lod_tier` in
`foreplay-player/src/persona_runtime.rs` (64–74) and its boundary test
(1359–1367: 5.999 Hero, 6.0 Near, 17.999 Near, 18.0 Crowd, 44.999 Crowd,
45.0 Impostor); `unified_scene_input` calls `update_lod_tiers` at line ~1066.
This unit test was not rerun this round.

## Blocker / remaining

- **Not the actual Player camera capture.** Lead clarified: actual Player
  camera = 1280×720 default, FOV60, camera after look_at. Need that GPU
  capture path. Our 512² Studio scaled target with preview FOV35 is a
  declared approximation and is not sufficient for G7-2.
- Even on that approximation the predeclared contract FAILS (hole at 18m,
  boundary-pop clusters at 6/18m, outside-hair >8 at all boundaries).
- No-visible-gap cannot be claimed; no G7-2 pass, no G7 candidate.
