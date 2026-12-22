# G7-2 Player boundary-pop round 59 — predeclared smoother ladder

**Status: round-59 candidate PASSES the predeclared round-59 contract at all
three boundaries** (same numeric thresholds as round 57; only the budget
ladder was superseded, chosen after round 58's boundary-pop failure). No
threshold changed after capture.

## 1. Predeclared contract (written before any round-59 capture)

`docs/persona/gates/G7-2-tolerance-contract-round59.json`

- Thresholds **identical** to round 57: silhouette IoU ≥ 0.99, uncovered gap
  bbox ≤ 2×2, interior hole ≤ 0.05 % of character mask, outside-hair/LOD
  channel delta ≤ 8/255, boundary pop cluster bbox ≤ 2×2, AA band 1 px.
- Shipping viewport 1280×720, vertical FOV 60, actual Player
  `unified_scene_input` / `render_offscreen_unified_hdr` camera path with the
  scene `Camera3D` after `look_at`.
- Only the ladder is superseded. The contract explicitly records that it was
  chosen after round 58's failure and predeclares a finite candidate sequence:
  - **L1** (2000-curve steps): 68005 / 66005 / 64005 / 62005
  - **L2** (1000-curve steps fallback): 68005 / 67005 / 66005 / 65005
  - **L3** (500-curve steps final fallback): 68005 / 67505 / 67005 / 66505
  - Decision rule: run L1, then L2 only if L1 fails, then L3 only if L2 fails;
    report the first that passes **all** round-57 threshold checks. If none
    passes report exact numbers. Thresholds never change.

## 2. Capture path (actual Player, hardware GPU)

Harness: `crates/foreplay-player/examples/g7_2_player_lod_capture.rs` with
`FOREPLAY_G7_2_LADDER`. Scene
`port_mounts/persona-tina-g1-runtime/Scene.fscn` → `Tina.persona.json` rev 0
via generic `PortablePersonaScene::load`; `Camera3D` FOV 60, target =
placement origin (0,0.8422838,0), position = origin + (0,0,d); 1280×720;
`used_hardware_gpu=true` for every capture, backend `Metal/wgpu30-Unified`,
adapter `Apple M5 (Metal)` — software fallback rejected. 19 captures per
candidate (13 main distances + 3 previous-tier same-distance + 3 groomless
baselines). Distances 3, 5.9, 6.0, 6.1, 12, 17.9, 18.0, 18.1, 30, 44.9,
45.0, 45.1, 60 m; measured origin distances exact; ascending through the real
frame path, descending tier assignment matched.

State in every capture: revision 0, source_skins 2, source_clips 3,
controls {}, no body-control state, groom counts (68005, 68005); the scene has
no `persona_cloth_playback`. Draw calls 12 (nohair 10).

## 3. Candidate results

### L1 — FAIL (6 m boundary pop only)

Budgets 68005 / 66005 / 64005 / 62005. At 18 m and 45 m all checks pass
(pop 1×1 and 0). At 6 m Hero→Near: IoU 1.0, gap 0, hole 1 px (0.0231 %,
1×1), outside-hair max δ 2, but boundary pop changed 27 px / 20 components,
largest **3×4** (area 6) > 2×2 → FAIL. Per predeclared rule proceed to L2.

### L2 — PASS at all three boundaries (chosen result)

Budgets **68005 / 67005 / 66005 / 65005** (1000-curve steps; 19 captures,
`port_mounts/persona-g7-2-player-round59-l2/`).

| boundary | prev→new | masks prev/new | IoU | symdiff | hair mask | gap px (after 1px AA) | hole px (%) | boundary pop px / comps / largest bbox / area | outside-hair max δ | verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 6 m | Hero→Near | 4336/4335 | 0.999769 | 1 | 291 | 0 | 1 (0.0231%) 1×1 | 16 / 14 / **1×2** / 2 | 1 | PASS |
| 18 m | Near→Crowd | 496/496 | 1.000000 | 0 | 50 | 0 | 0 (0%) | 1 / 1 / **1×1** / 1 | 0 | PASS |
| 45 m | Crowd→Impostor | 82/82 | 1.000000 | 0 | 12 | 0 | 0 (0%) | 0 / 0 / 0×0 / 0 | 0 | PASS |

All round-57 threshold checks pass: IoU ≥ .99; gap ≤ 2×2; hole ≤ 0.05 %;
outside-hair δ ≤ 8; boundary pop cluster ≤ 2×2. `all_boundaries_pass = true`.

Cost / real LOD delta (triangles from `WgpuFrameTelemetry`):
Hero 12,328,232 → Near 12,148,976 → Crowd 11,969,860 → Impostor 11,790,576.
Groom budgets drop by 1,000 curves per tier (68,005 → 67,005 → 66,005 →
65,005) and measured triangle deltas are 179,256 / 179,116 / 179,284
(Hero→Near→Crowd→Impostor). This is smaller
than round 58's 68005/60000/50000/40000 ladder (which failed pop 5×3 / 3×3 /
4×4) but is still a genuine, measured tier-differentiated LOD.

## 4. Camera-motion change vs tier-change pop (kept distinct)

The contract's boundary-pop criterion is the same-distance comparison:
previous-higher-tier budget capture vs current-tier budget capture at the
same camera and distance (the numbers in the table). The ordinary 0.1 m camera
step across the boundary additionally changes perspective/scale and is
reported only descriptively, not claimed against the 2×2 rule:

| camera step (L2) | changed >2 px | components | largest bbox | largest area |
|---|---:|---:|---:|---:|
| 5.9 → 6.0 m | 3238 | 102 | 96×170 | 2775 |
| 17.9 → 18.0 m | 257 | 37 | 10×23 | 106 |
| 44.9 → 45.0 m | 27 | 7 | 4×3 | 10 |

These are dominated by normal projection shift (matching the round-58
numbers) and are not tier-switch pop. The tier switch itself at the same
distance passes the ≤2×2 cluster rule under L2. Reverse-direction masks are
symmetric (absolute differences).

## 5. Reproduce / artifacts

```sh
FOREPLAY_G7_2_LADDER=68005,67005,66005,65005 \
  FOREPLAY_G7_2_OUT=port_mounts/persona-g7-2-player-round59-l2 \
  cargo run -p foreplay-player --example g7_2_player_lod_capture
python3 scripts/g7_2_player_lod_metrics.py \
  port_mounts/persona-g7-2-player-round59-l2 \
  docs/persona/gates/G7-2-tolerance-contract-round59.json
```

- contract: `docs/persona/gates/G7-2-tolerance-contract-round59.json`
- capture receipt: `port_mounts/persona-g7-2-player-round59-l2/player-capture-receipt.json`
- metrics: `port_mounts/persona-g7-2-player-round59-l2/metrics.json`
- probe: `docs/persona/research/g7-2-player-round59-probe.json`
- L1 run retained for the failed-candidate record:
  `port_mounts/persona-g7-2-player-round59-l1/`

CPU/headless fallback unchanged: SoftwareFallback only clears color and does
not rasterize Persona; headless ticks have no camera and stay HeroLod0. They
are not used as evidence.
