# G7-2 — four-tier groom-budget capture, pixel parity and cost (round 54)

**Status: partial G7-2 evidence; G7-2 remains FAIL.** This uses the existing
Studio `--persona-source` preview with the exact authored-groom budget mapping
of `strand_budget_for_lod`: Hero 68005 → Near 34002 (÷2) → Crowd 17001 (÷4) →
Impostor 0. Only the groom budget changes; body/skin/cloth/tissue draw sets are
shared (the source preview GLB is the 4-mesh assembled Head+body+top+shorts).
No alternate body/skin LOD mesh, cloth LOD, or impostor proxy exists.

Captures (512² front, neutral, subdiv2, same persona revision 0):
`port_mounts/persona-g7-2-lod-tiers-round54/`

| tier | budget | file | sha256 |
| --- | ---: | --- | --- |
| HeroLod0 | 68,005 | hero-lod0-budget68005.png | d21635aa… |
| NearLod1 | 34,002 | near-lod1-budget34002.png | 537b404e… |
| CrowdLod2 | 17,001 | crowd-lod2-budget17001.png | 0232357b… |
| ImpostorLod3 | 0 | impostor-lod3-budget0.png | 0b0e15a4… |

## Cost ladder (from the actual preview logs)

| tier | curves | packed segments | segment bytes | Preview capture ms | vs Hero |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hero | 68,005 | 6,094,372 | 585,059,712 | 2,724.8 | — |
| Near | 34,002 | 3,047,218 | 292,532,928 | 2,496.9 | −8.4 % time; 50.0 % seg/bytes |
| Crowd | 17,001 | 1,523,620 | 146,267,520 | 2,153.0 | −21.0 % time; 25.0 % seg/bytes |
| Impostor | 0 | 0 | 0 | 667.7 | −75.5 % time; 0 % groom |

`Preview capture` is a single-shot observation, not a controlled benchmark;
Capture wall (disk/tool overhead) varied 31–46 s and is not used. The
deterministic segment/byte drops are the real per-tier groom cost proof. At
Impostor only the hair pass is removed: all other draws remain shared.

## Visible parity (pixel checks vs same groomless baseline)

| tier | hair mask px | IoU vs Hero mask | symdiff vs Hero | changed px vs Hero | changed outside Hero hair-mask: any/>2/>10 max |
| --- | ---: | ---: | ---: | ---: | --- |
| Hero | 35,362 | 1.0 | 0 | 0 | — |
| Near | 32,006 | 0.904019 | 3,396 | 35,317 | 1,213 / 5 / 0 (max 4 levels) |
| Crowd | 28,949 | 0.817876 | 6,443 | 36,407 | 1,523 / 5 / 0 (max 4 levels) |
| Impostor | 0 | 0.0 | 35,362 | 37,207 | 1,845 / 0 / 0 (max 2 levels) |

Outside the Hero hair mask, skin/body/cloth pixels change by at most 4 levels
(only 5 px >2 at Near/Crowd, 0 >10; Impostor max 2). So identity/skin/cloth
pixel content is effectively unchanged — no skin hole or body gap introduced.
The hair silhouette **does** change: Near loses 3,396 mask px vs Hero, Crowd
6,443, Impostor loses all hair. There is no perceptual "no visible gap"
acceptance; these IoU values are measurements, not a predeclared threshold.

## Gaps (G7-2 still FAIL)

- Only authored-groom budget has a cost ladder. Body/skin/cloth/tissue draws
  are still shared across tiers; no alternate LOD meshes, no cloth LOD, no
  impostor billboard/proxy/cull.
- "No visible gap" across all four tiers is not proven: hair silhouette
  changes measurably at Near/Crowd and is fully removed at Impostor.
- No identity metric beyond pixel parity; no controlled repeated cost
  benchmark; no GPU screenshot parity harness beyond these staged captures.
- No predeclared tolerance exists for silhouette change.
