# Round 24 — compact LOD tier for the Studio authored groom (subdivision count)

**Status:** added a bounded, deterministic coarse LOD tier for the Studio
authored-groom hero pass: `--hair-look subdiv=N` sets Catmull-Rom sub-segments
per authored edge (dispatch `hero_strand_subdivisions`, default 2 unchanged).
`subdiv=1` keeps all 68,005 curves/roots and the full silhouette but halves
packed segments and memory:

| tier | curves | subdiv | packed segments | exact bytes / capacity | triangles (est.) | spec | a\* | chroma | L\* | mask | hairline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **LOD0 default** | 68,005 | 2 | 6,094,372 | 585,059,712 / 805,306,368 | 12.19 M | 8.2516 | 11.700 | 20.194 | 22.962 | 35,362 | 63/97 |
| **LOD1 compact** | 68,005 | **1** | **3,047,186** | **292,529,856 / 402,653,184** | **6.09 M** | **8.2122** | 11.736 | 20.242 | 22.980 | 35,260 | **63/97** |

Quality is near-lossless: spec −0.48 %, mask −0.29 % (102 px), hairline
unchanged, a\*/chroma/L\* +0.3 %/0.2 %/+0.1 %. Memory/segments/triangles **−50 %**.
Hash LOD1 `6283814a…`; default unchanged `d21635aa…` (verified).

Coarse tiers by **curve budget were rejected**: `--strand-budget 34003
--hair-look subdiv=1` (1,523,601 segments, 146.3 MB) drops hairline to 51/97
and mask −8.7 % (32,287); a 75 % budget (51,004, subdiv1) gives 56/97. They
lose the silhouette/hairline so they are not offered as a tier.
(`--strand-budget` unchanged; default still all 68,005 curves.)

Metrics: [hair-round24-metrics.json](research/hair-round24-metrics.json).
Board: `port_mounts/persona-mc-tina-hair-round24/pinned-hair-r24-lod-board.png`
(1536×512: default | LOD1 compact | rejected 34k tier, sha `c5252947…`).

## Changes
- `PersonaGpuFrameDispatch.hero_strand_subdivisions: u32` (default 2, both
  constructors); the hero upload uses it instead of the literal `2`.
- `PersonaSourceHairLook.hero_subdivisions: Option<u32>`; `--hair-look
  subdiv=1..4` (parser validates 1..=4); source intake sets the dispatch field
  and the segment/byte accounting uses it.
- Default path unchanged (`subdiv` absent → 2; hash `d21635aa…` verified).
- Studio-only: the Player already packs 1 subdivision per edge
  (`UnifiedAuthoredGroomDraw`); unchanged. No H06/default changes.

## Tests
- `--hair-look subdiv` parser checks (1 accepted; 0/5 rejected) in
  `hair_look_flag_tests`; `cargo test -p foreplay-editor --bin foreplay-editor`
  → **12 passed**. Other suites unchanged.

## Reproduce
```sh
SRC="/Users/xmacbookm5/Projects/persona/metahuman/MC Tina - Persona Wardrobe Fit Study/Tina.persona.json"
OUT=port_mounts/persona-mc-tina-hair-round24
target/debug/foreplay-editor --persona-source "$SRC" "$OUT/lod-subdiv1.png" front head --hair-look subdiv=1
# log: "Authored groom segments · 3047186 packed segments · 292529856 bytes · 402653184 capacity bytes"
cargo run -q -p foreplay-render --example persona_hair_metrics -- --groomed "$OUT/lod-subdiv1.png" \
  --baseline port_mounts/persona-mc-tina-hair-round10/pinned-face-front-0k-baseline.png --log "$OUT/lod-subdiv1.log" --out "$OUT/lod-subdiv1.json"
```

## Honest residual
- LOD1 halves segment memory/triangles, not the curve vertices (still 68,005
  curves). It is a Studio-only tier; Player already uses 1 subdivision and was
  not changed. Curve-budget tiering would reduce further but breaks hairline
  (51–56/97) — rejected. No card baking. One 512² front view; no parity claim.
