# Round 19 — source-tint-aware H06 fill normalisation + Player H06 volume path

**Status:** added a bounded chroma-retention factor `shadow_chroma`
(`shadow_energy.z`) to the H06 fill and tested it on MessyWavy, High Bun and
Low Bun. A single setting — **fill 6.0, chroma retention 0.5** — clears the
"spec and chroma not worse than no-shadow" guard on all three styles, but it is
not a clean stylistic win (MessyWavy L\* +19 %, High Bun a\* overshoots to
18.2). Also **wired the H06 voxel path into the Player runtime** behind
`FOREPLAY_PLAYER_AUTHORED_GROOM_SELF_SHADOW=1` and measured it. No default
change; H06 remains opt-in. **No parity claim.**

Metrics: [hair-round19-metrics.json](research/hair-round19-metrics.json).
Boards: [3-style normalized](../../port_mounts/persona-mc-tina-hair-round19/pinned-hair-r19-normalized-3style-board.png)
(1024×1536: wavy / High / Low, left no-shadow, right fill 6 c0.5),
[Player H06](../../port_mounts/persona-mc-tina-hair-round19/pinned-hair-r19-player-h06-board.png)
(1536×512: Player default | Player H06 | Player no-groom).

---

## 1. Why the bun albedo gets too warm / the normalisation knob

Round 18 showed the bun PGDRAW per-strand tints are warm
(.2389, .1037, .0408) vs MessyWavy's grey (.4413). `base_albedo =
exp(-sqrt(sigma_a)*2.4) * tint` therefore has a much more saturated colour on
buns; the Round-17 fill did `base_albedo * ...`, so at the same fill weight it
added far more chroma on the buns (a\* 14.7→20.0) and also lifted spec.

Round-19 shader change (hero WGSL):

```wgsl
let fill_luma = dot(base_albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
let fill_albedo = mix(vec3<f32>(fill_luma), base_albedo, clamp(u_hero.shadow_energy.z, 0.0, 1.0));
let shadow_fill = fill_albedo * (0.20 + 0.80 * sin_tl) * (1.0 - transmittance)
    * max(u_hero.shadow_energy.y, 0.0) * light_rad * 0.31830989;
```

`shadow_energy.z` is **chroma retention** (`1` = old full-colour fill,
`0` = achromatic luminance only). It is set from the new look override
`shadow_chroma` (`PersonaSourceHairLook.shadow_fill_chroma`,
`PersonaGpuFrameDispatch.hero_shadow_fill_chroma`; default 1.0 — old behaviour).
This is the "source-tint-aware compensation": it normalises how much of the
warm source-tint chroma the fill may add.

## 2. Sweep (High Bun, fill × chroma retention) — spec / a\* / chroma / L\*

| fill | chroma ret. | spec | a\* | chroma | L\* |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 1.0 (Round 17) | 4.412 | 24.29 | 32.55 | 22.01 |
| 5 | 0.5 | 5.130 | 17.19 | 23.04 | 20.68 |
| 5 | 0.25 | 5.455 | 12.85 | 17.53 | 20.18 |
| 5 | 0.0 | 5.684 | 8.15 | 12.00 | 19.87 |
| 3 | 0.25 | 8.350 | 11.53 | 15.70 | 17.05 |
| 6 | 0.5 | **4.338** | 18.15 | 24.40 | 22.14 |
| 8 | 0.5 | 3.375 | 19.72 | 26.61 | 24.78 |

High Bun no-shadow baseline: spec 4.759, a\* 14.75, chroma 19.68, L\* 20.38.
Lowering chroma retention lowers chroma but **raises** spec ratio; to get spec
back you need more fill, which pushes a\* back up. Fill 6 / chroma 0.5 is the
first point that clears both guards for High Bun.

## 3. One setting across all three styles: fill 6.0, chroma 0.5

| metric | wavy no-shadow | wavy f6 c.5 | High no-shadow | High f6 c.5 | Low no-shadow | Low f6 c.5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| spec p95/p50 | 8.2516 | **5.017** | 4.759 | **4.338** | 6.013 | **5.587** |
| mean a\* | 11.700 | 11.927 | 14.745 | 18.153 | 15.153 | 16.550 |
| chroma | 20.194 | 21.246 | 19.680 | 24.403 | 20.714 | 22.669 |
| L\* | 22.962 | 27.317 | 20.378 | 22.139 | 22.208 | 23.079 |
| mask px | 35,362 | 35,459 | 29,098 | 29,098 | 17,650 | 17,652 |
| hairline (wavy arc) | 63/97 | 63/97 | 0/97* | 0/97* | 0/97* | 0/97* |

\*buns use the Round-16 centre-column hairline proxy: y=144 unchanged.

All three satisfy the stated guard "spec and chroma both not worse than
no-shadow". **But it is not a clean look win:** MessyWavy L\* rises +19 %
(27.3, further from UE ~19.4) despite only +2 % a\*; High Bun a\* overshoots
the UE ROI value (15.36 → 18.15). The guard is met numerically; the appearance
is not uniformly better. A *fully* source-tint-aware automatic rule
(e.g. deriving chroma retention/fill from tint chroma) is not settled — 0.5 is
a bounded hand-tested value, not a derived law. Keep the per-style Round-17
setting (wavy fill 3 c1) and H06 opt-in; do not apply fill 6 c0.5 blindly.

## 4. Player H06 volume path — implemented, opt-in, measured

- `UnifiedAuthoredGroomDraw` now carries `voxel_grid: Option<Arc<HairVolumeVoxelGrid>>`
  + `shadow_fill` / `shadow_chroma` (`with_self_shadow(grid, fill, chroma)`,
  `has_self_shadow()`).
- `AuthoredGroomPass::stage` passes the real grid to `from_params`, calls
  `pass.upload_voxel_grid(device, queue, grid, direction)` once per grid
  identity (tracked with Arc::ptr_eq) and sets `shadow_energy = [1, fill, chroma, 0]`.
  Without a grid it keeps the 4³ placeholder and `[1,0,1,0]` → output unchanged.
- `PortableGroom::draw` (Player) builds
  `HairVolumeVoxelGrid::from_strands(&strated_world_strands, [32,32,32], 0.016,
  2.0, 0.0)` (cached with the pose via PreparedGroom) when
  `FOREPLAY_PLAYER_AUTHORED_GROOM_SELF_SHADOW=1`, attaching fill 3.0 /
  chroma 1.0 (the MessyWavy setting).
- Player capture (`Scene.fscn`, 512², 68,005 curves): enabled run took
  19.83 s, max RSS 1,719,566,336 B, peak footprint 3,498,052,200 B, neutral
  groom coverage 27,640 px (no-shadow 27,663), posed 30,071, pose-change
  98,696.
- Player neutral metrics no-shadow → H06: spec p95/p50 **1.525→1.424
  (−6.6 %)**, a\* **7.780→8.485**, b\* 8.05→10.70, chroma **13.944→16.503
  (+18.3 %)**, L\* 44.107→44.33, luma p50 .148→.149, p95 .226→.212, mask
  27,663→27,640. **17,703 / 262,144 px changed (6.75 %)**.
- Default Player output unchanged: `Player - Neutral.png` sha e957b146… ==
  Round 15. Studio default d21635aa… and Studio H06 2a9c2554… unchanged too.
- Note: Player H06 currently wires the **MessyWavy fill 3 / chroma 1**. On buns
  fill 3 c1 is not safe (§3, Round 18) — Player env is for the MessyWavy path
  and not style-general.

## 5. Tests / reproduction

| test | result |
| --- | --- |
| foreplay-render `persona_hair_gpu::tests` | 7 passed (shadow_energy default now `[1,0,1,0]`) |
| foreplay-render `authored_grooms::tests` | 4 passed (new `unified_draw_self_shadow_is_opt_in_and_carries_grid`) |
| foreplay-editor bin | 11 passed (look parser `shadow_chroma=0.5`) |
| foreplay-player groom | 4 passed |

```sh
SRC=…/MC Tina - Persona Wardrobe Fit Study/Tina.persona.json
target/debug/foreplay-editor --persona-source "$SRC" "$OUT/wavy-h06-f6-c0.5.png" front head \
  --hair-self-shadow --hair-look shadow_fill=6.0,shadow_chroma=0.5
FOREPLAY_PLAYER_AUTHORED_GROOM_SELF_SHADOW=1 \
  target/debug/examples/persona_authored_groom_capture "$STUDY/Scene.fscn" "$STUDY/No Groom.fscn" "$OUT/player-h06"
```

## 6. Honest residual

- Guard-clean at fill 6/c.5 on all three but **not a clean look win** (wavy
  L +19 %, High a\* 18.2). The chroma retention is a bounded hand-tested
  scalar, not derived from source tint; a truly source-tint-derived rule is
  still open.
- Player H06 is opt-in via env and uses the MessyWavy setting; buns are not
  safe at fill 3 c1 (Round 18). Player H06 numbers are Player-camera/lighting,
  not directly comparable to Studio.
- No default change. H06 stays opt-in. One 512² front view per style; no UE
  pixel-aligned target; no parity claim.
