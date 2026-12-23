# Round 15 — H05 dual-scatter weight pass (ROUND15 default)

**Round 16 follow-up:** the ROUND15 look + all-curve default were evaluated unchanged on the original coiled-bun variants (High Bun / Low Bun, 24,576 curves): no break, chroma up. See [tina-hair-round16.md](tina-hair-round16.md).

**Status:** new default `AuthoredGroomLook::ROUND15` = Round-14 look with
**melanin 0.83 → 0.93** and **`dual_scatter_scale` 2.25** (the hero-strand
dual-scatter / multiple-bounce weight 0.55 → **1.2375**). At 68,005 curves,
same camera:

| metric | Round 14 | Round 15 | Δ |
| --- | ---: | ---: | ---: |
| **mean_lab_a** | 10.3555 | **11.6998** | **+13.0 %** |
| **mean_chroma_ab** | 18.9659 | **20.1940** | **+6.5 %** |
| mean_lab_b | 13.8042 | 14.3273 | +3.8 % |
| mean_lab_l | 22.8959 | 22.9615 | +0.29 % |
| luma p50 / p95 | .026382 / .221092 | .026741 / .220661 | +1.36 % / −0.19 % |
| **spec p95/p50** | **8.3803** | **8.2516** | **−1.54 %** |
| hairline arc | 63/97 | **63/97** | unchanged |
| hair_mask_px | 35,331 | 35,362 | +31 (+0.09 %) |
| hf_luma_energy | .002405 | .002373 | −1.36 % |

PNG `d21635aa…` (== `sweep-i2.png`). `--hair-round14-look` reproduces the
Round-14 default `63a83f0e…`; `--hair-round12-look` `f96e6e03…`;
`--hair-legacy-look` the Round-10 `5126a90a…`. Player env
`FOREPLAY_PLAYER_AUTHORED_GROOM_ROUND14=1` reproduces the Round-14 Player PNG
`3882769849…`. **No parity claim.**

---

## 1. What was tried (H05 probe, not a full Zinke dual-scatter rewrite)

The hero-strand WGSL already had a multiple-bounce ("dual scatter") term:
`multi_bounce_tint = mix(base_albedo^2, base_albedo, transmittance)` multiplied
by `u_hero.light_color_dual_scatter.w` (weight 0.55 on the authored path,
0.55 from `from_params` on the Player path). This round exposed that weight as
a shared look field and swept it instead of rewriting the scattering model.

Code changes:
- [authored_groom.rs](../../crates/foreplay-persona/src/authored_groom.rs):
  `AuthoredGroomLook.dual_scatter_scale: f32` (all legacy/R12/R14 consts 1.0),
  `AUTHORED_GROOM_DUAL_SCATTER_WEIGHT = 0.55`, new `ROUND15` const and
  `Default = ROUND15`. `ROUND14` stays (ROUND15 with melanin .83, scale 1.0).
- [persona_gpu.rs](../../crates/foreplay-render/src/persona_gpu.rs):
  `PersonaGpuFrameDispatch.hair_dual_scatter_scale` (default 1.0) multiplies
  `hero_uniforms.light_color_dual_scatter[3]` (0.55 × scale).
- [authored_grooms.rs](../../crates/foreplay-render/src/unified_pipeline/authored_grooms.rs):
  the shared unified pass sets `uniforms.light_color_dual_scatter[3] =
  0.55 × look.dual_scatter_scale` (Player path gets the same weight).
- [source_intake.rs](../../crates/foreplay-editor/src/persona_studio/source_intake.rs):
  sets the dispatch scale from the look/override; the `Authored hair look` log
  line ends `· dual 2.250`.
- [main.rs](../../crates/foreplay-editor/src/main.rs): `--hair-look …,dual=`
  override; `--hair-round14-look` flag; shared `shared_hair_look` helper.
- Player [groom.rs](../../crates/foreplay-player/src/portable_persona/groom.rs):
  `FOREPLAY_PLAYER_AUTHORED_GROOM_ROUND14=1` env; default picks ROUND15.
- H06 self-shadow is untouched and stays **off**.

## 2. Sweep — 31 variants at 68,005 (bounded)

All with `--strand-budget 68005`, same camera. Full params+metrics in
[hair-round15-metrics.json](research/hair-round15-metrics.json) (`sweeps.*`).

**A. dual-only** (`--hair-look dual=X`, Round-14 look otherwise):

| dual | a* | chroma | L* | spec | hairline |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 (off) | 7.34 | 13.58 | 19.04 | 10.87 | 63/97 |
| 0.5 | 9.05 | 16.46 | 21.02 | 9.58 | 63/97 |
| 1.0 (=R14) | 10.36 | 18.97 | 22.90 | 8.38 | 63/97 |
| 1.25 | 10.90 | 20.08 | 23.77 | 7.60 | **61/97** |
| 1.5 | 11.38 | 21.10 | 24.61 | 6.93 | 61/97 |
| 2.0 | 12.21 | 22.92 | 26.17 | 5.78 | 61/97 |
| 3.0 | 13.40 | 25.86 | 28.90 | 4.26 | 60/97 |

Dual scattering is a real chroma lever (a* up to 13.4, chroma 25.9) and lowers
spec — but above 1.0× the brighter hair drops 2 hairline samples. Not adopted
uncompensated.

**B. brightness-compensated dual** (melanin / tint scale): guard-clean rows
(hairline 63, spec ≤ 8.380):
- g7 dual 1.5, melanin .88 → a* 11.06, chroma 19.75, spec 8.15
- h1 dual 2.0, melanin .92 → a* 11.48, chroma 19.95, spec 8.32
- i1 dual 2.0, melanin .90, tint ×.95 → a* 11.54, chroma 20.38, spec 7.88
- **i2 dual 2.25, melanin .93 → a* 11.70, chroma 20.19, spec 8.25** ← adopted
- h8 dual 1.75, tint ×.82 → a* 11.07, chroma 20.44, spec 7.35
- h5 dual 2.5, melanin .95 → a* 11.58, chroma 19.63, **spec 8.74** (spec worse, rejected)
- h2 dual 2.0, melanin .90 → a* 11.76, chroma 20.80, **hairline 62** (rejected)

i2 is the best guard-clean point (highest a* with spec still below Round 14,
hairline 63, mask +0.09 %). Higher-a* candidates (h2 11.76, h6 11.80, d20 12.21,
d30 13.40) all break hairline (61–62/97) or spec.

**UE directional ROI** (hand boxes, not segmented): UE (19.38, 15.36, 16.97),
Round 14 (20.96, 9.19, 12.41) → Round 15 (21.11, **10.74**, 13.10). a* gap
narrowed ~10 % relative per round but still far from ~15.4 **— not closed, no
parity claim**.

## 3. Player at ROUND15

Rebuilt Player capture example; default now ROUND15 via the shared look.
- neutral coverage 27,663 px (R14 27,649); posed 30,091; pose change 98,774;
  triangles 12,310,928; rendered curves 68,005; wall 14.71 s; max RSS
  1,758,101,504 B this run; peak footprint 3,481,635,384 B.
- Player neutral R14 → R15: mean a* 6.842 → **7.780 (+13.7 %)**, chroma 13.117 →
  13.944 (+6.3 %), L* 44.463 → 44.107, spec ratio 1.5787 → 1.5254 (−3.4 %),
  mask 27,649 → 27,663.
- changed px R15 vs R14 (Player neutral): **9,978 / 262,144 (3.81 %)**.
- `FOREPLAY_PLAYER_AUTHORED_GROOM_ROUND14=1` reproduces R14 Player PNG
  `3882769849…` exactly. Player buffer unchanged (3,047,186 segments /
  402,653,184 B capacity).
- Player absolute a* is lower than Studio's (lighting/camera/tonemap differ).

## 4. Honest residual

- H05 here = **calibration of the existing dual-scatter weight**, not a new
  physically exact dual-scattering algorithm (no new Zinke terms / no volumetric
  transport). The dual term's weight is now a shared look field.
- Chroma gap not closed: mean a* 11.70 vs UE ROI ~15.4. Pure dual weight can go
  higher (a* 12–13.4) but costs hairline; guard-clean maximum found is i2.
- H06 self-shadow unchanged/off (still fails its gate from Round 10).
- One groom / one 512² view / one light rig; UE ROI hand boxes, not a segmented
  mask; no parity claim.
- `tint_rgb` scale is not applied to the per-vertex-colour path (unchanged);
  per-vertex colour still Studio-CLI-only (not wired to Player).

## 5. Tests / reproduction

| Command | Result |
| --- | --- |
| `cargo test -p foreplay-persona --lib authored_groom` | 4 passed |
| `cargo test -p foreplay-render --lib authored_grooms::tests` | 3 passed |
| `cargo test -p foreplay-render --lib persona_hair_gpu::tests` | 6 passed |
| `cargo test -p foreplay-player --lib groom` | 4 passed |
| `cargo test -p foreplay-editor --bin foreplay-editor` | 11 passed |
| `cargo test -p foreplay-editor --lib source_intake::tests` | 10 passed, 3 ignored |

```sh
SRC="/Users/xmacbookm5/Projects/persona/metahuman/MC Tina - Persona Wardrobe Fit Study/Tina.persona.json"
OUT=port_mounts/persona-mc-tina-hair-round15
target/debug/foreplay-editor --persona-source "$SRC" "$OUT/studio-default.png" front head             # ROUND15
target/debug/foreplay-editor --persona-source "$SRC" "$OUT/studio-round14-look.png" front head --hair-round14-look
target/debug/foreplay-editor --persona-source "$SRC" "$OUT/sweep-i2.png" front head --strand-budget 68005 \
  --hair-look dual=2.25,melanin=0.93

STUDY="/Users/xmacbookm5/Projects/persona/metahuman/MC Tina - Persona Player Strand Study"
target/debug/examples/persona_authored_groom_capture "$STUDY/Scene.fscn" "$STUDY/No Groom.fscn" "$OUT/player-round15"
FOREPLAY_PLAYER_AUTHORED_GROOM_ROUND14=1 target/debug/examples/persona_authored_groom_capture \
  "$STUDY/Scene.fscn" "$STUDY/No Groom.fscn" "$OUT/player-round14"
```

Boards: [pinned-hair-r15-round14-vs-dual-board.png](../../port_mounts/persona-mc-tina-hair-round15/pinned-hair-r15-round14-vs-dual-board.png)
(1024×512: left R14, right R15), [pinned-hair-r15-dual-sweep-board.png](../../port_mounts/persona-mc-tina-hair-round15/pinned-hair-r15-dual-sweep-board.png)
(1024×1024: R14 / dual 1.25 / dual 2.0 / i2). Metrics:
[hair-round15-metrics.json](research/hair-round15-metrics.json).
