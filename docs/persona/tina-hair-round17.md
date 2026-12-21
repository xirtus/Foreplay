# Round 17 — H06 self-shadow revisited: an energy-redistributing fill

**Round 18 follow-up:** fill 3.0 is **not** general — bun styles break (spec +46 %/+19 %, a* 20/17.5). See [tina-hair-round18.md](tina-hair-round18.md).

**Status:** H06 self-shadow can pass the gate with a bounded fix. The old
full-strength volume shadow (fill 0) still **fails** (spec p95/p50 8.25 →
**11.65**, +41 %). Adding a calibrated **diffuse multiple-scatter fill** for the
blocked direct energy and keeping it opt-in (`--hair-self-shadow`, default
`shadow_fill = 3.0`) gives, at 68,005:

| metric | Round 15 default (no shadow) | old H06 (fill 0) | **H06 fill 3.0 (new opt-in)** | Δ vs R15 default |
| --- | ---: | ---: | ---: | ---: |
| spec p95/p50 | 8.2516 | 11.6480 | **7.5831** | **−8.1 %** |
| mean_lab_a | 11.6998 | 8.2484 | **13.8146** | **+18.1 %** |
| mean_chroma_ab | 20.1940 | 14.5613 | **23.6917** | **+17.3 %** |
| mean_lab_l | 22.9615 | 17.7105 | 23.4211 | +2.0 % |
| luma p50 / p95 | .026741 / .220661 | .018796 / .218940 | .028990 / .219830 | +8.4 % / −0.4 % |
| hair_mask_px | 35,362 | 35,413 | 35,459 | +0.27 % |
| hairline_arc | 63/97 | 63/97 | **63/97** | unchanged |
| hf_luma_energy | .0023725 | .0022727 | .0024269 | +2.3 % |

H06 stays **opt-in** (`--hair-self-shadow`). The default no-shadow render is
byte-identical to Round 15 (`d21635aa…`); old H06 is restored with
`--hair-self-shadow --hair-look shadow_fill=0.0` (`0d24014b…`).

---

## 1. What changed

Shader (hero strands, `persona_hair_gpu.rs`):

```wgsl
let transmittance = clamp(mix(1.0, shadow_sample.x, sh_strength), 0.0, 1.0);
...
let shadow_fill = base_albedo * (0.20 + 0.80 * sin_tl)
    * (1.0 - transmittance) * shadow_fill_weight * light_rad * 0.31830989;
let final_rgb = min((direct_lit + ms_lit + shadow_fill) * ... + ambient, 8.0);
```

- New `HeroStrandUniformsGpu.shadow_energy: [f32;4]` = `[strength, fill, 0, 0]`
  (defaults `[1.0, 0.0, 0, 0]` reproduce the old look exactly).
- `strength` lerps the volume transmittance toward 1 (1 = full shadow).
- `fill` re-emits the blocked direct energy `(1 − transmittance)` as diffuse
  multiple scattering using the saturated `base_albedo`, the same directional
  factor as the existing dual-scatter term. With fill 0 the shader behaves as
  before.
- `PersonaGpuFrameDispatch.hero_shadow_strength` / `.hero_shadow_fill` (1.0 /
  0.0 defaults) carry it; Studio's `src.../source_intake.rs` sets them from
  `--hair-look shadow_strength=…,shadow_fill=…`. When `--hair-self-shadow` is
  on, the fill default is **3.0**; without the flag the fill is 0.
- `--hair-look` parser gained `shadow_strength` and `shadow_fill` keys. No
  Player change (Player has no self-shadow volume path).

**Honesty about "energy-conserving":** the fill re-injects the blocked direct
energy as multiple scattering, but the passing point needs the calibrated
weight **3.0**. The literal 1:1 blocked-energy fill (`fill = 1.0`) only gets
spec ratio to 10.72 — still a fail. So this is a *calibrated* energy-
redistributing fill, not a strict energy-conservation proof. `fill = 2.5` is
still 8.317 (+0.8 %); `3.0` is the first sampled point that clears the baseline.

## 2. Sweep — fill weight at 68,005 (`--hair-self-shadow`)

Full table in [hair-round17-metrics.json](research/hair-round17-metrics.json)
(`fill_sweep`). Strength fixed at 1.0.

| fill | spec | a* | chroma | L* | mask | hairline |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 (old H06) | 11.648 | 8.25 | 14.56 | 17.71 | 35,413 | 63/97 |
| 0.5 | 11.242 | 9.54 | 16.26 | 18.61 | 35,413 | 63/97 |
| 1.0 | 10.725 | 10.79 | 18.14 | 19.66 | 35,409 | 63/97 |
| 1.5 | 9.926 | 11.74 | 19.78 | 20.69 | 35,415 | 63/97 |
| 2.0 | 9.108 | 12.54 | 21.24 | 21.66 | 35,427 | 63/97 |
| 2.5 | 8.317 | 13.22 | 22.54 | 22.57 | 35,437 | 63/97 |
| **3.0** | **7.583** | **13.81** | **23.69** | **23.42** | 35,459 | 63/97 |
| 3.5 | 6.913 | 14.34 | 24.74 | 24.22 | 35,473 | 63/97 |
| 4.0 | 6.353 | 14.79 | 25.68 | 24.98 | 35,481 | 63/97 |

Hairline is **63/97 for every fill**; mask drifts only +0.3 % at fill 3.0.
More fill keeps lowering spec and raising chroma up to fill 4 (a* 14.8 ≈ UE ROI
15.36, chroma 25.7); 3.0 was chosen as the first clean passing point (smaller
change). Diffuse fill raises chroma because it returns the light through the
saturated albedo (physically consistent with multiple scattering).

**Net effect vs the previous look:** 21,678 of 262,144 pixels changed (8.27 %,
threshold >2/255), mean |channel diff| 9.75 over changed pixels. Old H06
changed 24,508 px with mean 26.0 (a much darker image).

## 3. Boards / artifacts

- `port_mounts/persona-mc-tina-hair-round17/pinned-hair-r17-h06-3way-board.png`
  (1536×512: R15 no-shadow | old H06 | H06 fill 3.0; sha `2482dc0e…`)
- `.../pinned-hair-r17-h06-fill-sweep-board.png` (2048×512: fill 0.5 | 1.5 | 3.0 | 4.0; sha `cf294c5b…`)
- `.../hair_metrics_round17.json` • docs copy
  [hair-round17-metrics.json](research/hair-round17-metrics.json)
- captures: `h06-current-68k.png` (old H06, `0d24014b…`), `h06-fill*.png`,
  `verify-default-noshadow.png` (`d21635aa…`), `verify-h06-default.png`
  (`2a9c2554…`), `verify-h06-oldfill0.png`.

## 4. Tests

| command | result |
| --- | --- |
| `cargo test -p foreplay-render --lib persona_hair_gpu::tests` | **7 passed** (new `round17_shadow_energy_default_is_full_strength_no_fill`) |
| `cargo test -p foreplay-editor --bin foreplay-editor` | 11 passed (look parser now also checks `shadow_strength=0.5,shadow_fill=3.0`) |
| `cargo test -p foreplay-editor --lib source_intake::tests` | 10 passed, 3 ignored |
| `cargo test -p foreplay-render --lib authored_grooms::tests` | 3 passed |
| `cargo test -p foreplay-persona --lib authored_groom` | 5 passed |
| `cargo test -p foreplay-player --lib groom` | 4 passed |

Reproduce:

```sh
SRC="/Users/xmacbookm5/Projects/persona/metahuman/MC Tina - Persona Wardrobe Fit Study/Tina.persona.json"
OUT=port_mounts/persona-mc-tina-hair-round17
target/debug/foreplay-editor --persona-source "$SRC" "$OUT/h06-new-default.png" front head --hair-self-shadow
target/debug/foreplay-editor --persona-source "$SRC" "$OUT/h06-old.png" front head --hair-self-shadow --hair-look shadow_fill=0.0
target/debug/foreplay-editor --persona-source "$SRC" "$OUT/sweep-fill30.png" front head --hair-self-shadow --hair-look shadow_fill=3.0
```

## 5. Honest residual

- The fill weight 3.0 is a **calibrated** multiple-scatter gain, not a strict
  energy-conservation proof; `fill = 1.0` does not pass. Volumetric transport
  is still Beer-Lambert raymarch over the 32³ density grid (2.3 s volume build).
- One groom, one 512² front view, same camera; no UE pixel-aligned target.
- H06 stays **opt-in** (`--hair-self-shadow`). Default no-shadow output is
  byte-identical to ROUND15; other styles are unchanged (H06 not evaluated on
  them this round). No parity claim.
- Old H06 / other look flags remain reproducible (`shadow_fill=0.0`,
  `--hair-round14-look`, `--hair-round12-look`, `--hair-legacy-look`).
