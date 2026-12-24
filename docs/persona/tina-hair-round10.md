# Round 10 — pinned Studio strand budget: 20,000 vs 68,005, and opt-in self-shadow

**Status:** the 20,000-vs-68,005 density confound in the pinned Studio capture is
removed and the budget is now an explicit parameter (`--strand-budget`, never a
hard-coded 20,000). The same camera/lights were re-shot at **68,005 rendered
curves**, a `hair_metrics.json` harness was added, and the existing
`HairVolumeVoxelGrid` self-shadow was wired behind `--hair-self-shadow`.
**H06's gate fails** (spec p95/p50 rises), so self-shadow is opt-in and is not
the default. **No hair parity claim.**

> **Round 12 follow-up (2026-12-20):** the authored-groom default sheen
> roughness is now 0.55 / 0.75 (was 0.22 / 0.34). At 68,005 curves this cuts
> spec p95/p50 11.17 → 8.44 (−24.4 %) with the hairline unchanged; see
> [tina-hair-round12.md](tina-hair-round12.md). Pass `--hair-legacy-look` to
> reproduce this report's exact 68k PNG hash (`5126a90a…`). The per-vertex
> colour authority (H02) is opt-in (`--hair-vertex-colour`).

This pass read [tina-hair-round9.md](tina-hair-round9.md) and the research
[hair-research.md](research/hair-research.md). It changed editor/renderer
source and added one metrics example; **no source asset, groome, or capture from
Round 9 was overwritten**.

---

## 1. Code that changed

| File | Change |
| --- | --- |
| [crates/foreplay-editor/src/main.rs](../../crates/foreplay-editor/src/main.rs) | `--strand-budget N` and `--hair-self-shadow` flags (`extract_strand_budget_flag`, `extract_presence_flag`), parsed before the `--persona-source` positional check. Prints `Capture wall · N ms`. Unit tests: `strand_budget_flag_tests` (4) + `hair_self_shadow_flag_tests` (1). |
| [crates/foreplay-editor/src/persona_studio.rs](../../crates/foreplay-editor/src/persona_studio.rs) | `inspect_character_source_comparison_with_strand_budget(path, png, angle, focus_head, hair, strand_budget, hair_self_shadow)`. The old `inspect_character_source_comparison` delegates with `(None, false)`. |
| [crates/foreplay-editor/src/persona_studio/source_intake.rs](../../crates/foreplay-editor/src/persona_studio/source_intake.rs) | `inspect_with_hair(..., strand_budget, hair_self_shadow)` threaded down to `inspect_glb_geometry`. `resolved_authored_strand_budget`: `None → 20,000` (unchanged default), `Some(0) → 0` (groomless reference), `Some(n) → n` (uniform stride; `strands_at_pose` clamps to the curve count). Logs `Authored groom segments · S packed segments · B bytes · C capacity bytes`, `Authored groom volume · …`, `Preview capture · … ms`. |
| [crates/foreplay-persona/src/authored_groom.rs](../../crates/foreplay-persona/src/authored_groom.rs) | Test asserts budget semantics: `0` → empty (groomless), `>= curve_count` → all curves. |
| [crates/foreplay-render/examples/persona_hair_metrics.rs](../../crates/foreplay-render/examples/persona_hair_metrics.rs) | New example: computes `hair_metrics.json` from a groomed/baseline PNG pair + editor log. |

No upload-code change was needed. The existing
`PersonaHeroStrandPass::reserve_segments` power-of-two capacity accepted
6,094,372 segments (**671,088,640 B** capacity) on this device through
`WgpuRenderDevice`'s raised limits (`wgpu_backend.rs::raised_limits_for`,
min(1 GiB, adapter) storage binding / min(2 GiB, adapter) buffer). Default
behaviour is unchanged: without the new flags the 20,000-curve capture is
bit-identical to Round 9 (`778fb9bd…`).

### CLI

```text
foreplay-editor --persona-source INPUT [OUT.png [studio|front|profile [head [hairmode]]]] \
    [--strand-budget N] [--hair-self-shadow]
```

`--strand-budget 0` is the groomless reference used by the metrics.
`--strand-budget 68005` draws every pinned curve.
`--hair-self-shadow` builds the density volume; omit it for the default look.

---

## 2. The comparison: same camera, 20,000 vs 68,005

Command (source = the pinned Wardrobe Fit Study `Tina.persona.json`):

```sh
target/debug/foreplay-editor --persona-source "$SRC" \
  port_mounts/persona-mc-tina-hair-round10/pinned-face-front-68k.png \
  front head --strand-budget 68005
```

Log:

```text
Authored groom · 20000 rendered curves · 68005 packed · 68005 pinned roots
Authored groom segments · 1792374 packed segments · 143389920 bytes · 167772160 capacity bytes
...
Authored groom · 68005 rendered curves · 68005 packed · 68005 pinned roots
Authored groom segments · 6094372 packed segments · 487549760 bytes · 671088640 capacity bytes
```

### Metrics (`hair_metrics.json`, schema `foreplay.hair-metrics/1`)

| metric | 20k (default) | 68,005 | Δ |
| --- | ---: | ---: | ---: |
| rendered_curves | 20,000 | **68,005** | ×3.40 |
| packed_segments | 1,792,374 | **6,094,372** | ×3.40 |
| segment_bytes (exact) | 143,389,920 | **487,549,760** | ×3.40 |
| segment_capacity_bytes (pow2) | 167,772,160 | **671,088,640** | ×4.00 |
| preview_ms (single run) | 1318.2 | 2590.3 | ×1.96 |
| hair_mask_px | 30,918 | **36,268** | **+17.30 %** |
| hair_mask_frac | 0.117943 | 0.138351 | +0.020408 |
| mean_lab_l | 27.5089 | 21.2856 | −22.62 % |
| mean_lab_a | 11.0555 | 8.3941 | −24.07 % |
| mean_lab_b | 16.8343 | 11.8959 | −29.34 % |
| mean_chroma_ab | 21.9633 | 16.6524 | −24.18 % |
| luma_p50 | 0.028983 | 0.021410 | −26.13 % |
| luma_p95 | 0.269292 | 0.239065 | −11.22 % |
| spec_ratio (p95/p50) | 9.291265 | 11.165879 | **+20.18 %** |
| hairline_arc_frac (48/97 → 63/97) | 0.494845 | **0.649485** | +15.46 pts |
| hf_luma_energy | 0.006510611 | 0.005244220 | −19.45 % |

Interpretation, holding back on parity claims:

- **The "thinner" confound is real and now measured.** At all 68,005 curves the
  hair mask is **+17.30 %** larger, the fixed forehead hairline arc goes from
  **48/97 → 63/97** covered samples, and high-frequency luminance energy drops
  19.45 %. The full-density panel is visibly fuller than the Round 9 20k tile.
- The full set is also darker/more saturated-loss than the 20k sample: mean L\*
  27.51 → 21.29, chroma 21.96 → 16.65. That is what more overlapping strands do
  under the current shading, not evidence of a hue fix.
- **The highlight ratio went the wrong way for "shinier":** spec p95/p50 rose
  9.29 → 11.17 (+20 %): the median drops with more occluding strands while the
  highlights stay. So density alone does not close the shine complaint.
- This is still **not** a UE comparison. It is the same-camera 20k-vs-68k
  evidence the Round 9 board was missing.

### Boards (all in ignored `port_mounts/persona-mc-tina-hair-round10/`)

- [pinned-hair-20k-vs-68k-board.png](../../port_mounts/persona-mc-tina-hair-round10/pinned-hair-20k-vs-68k-board.png)
  — 1024×512, left 20k, right 68,005; sha256 `701ff44a…836c1f`.
- [pinned-hair-budget-selfshadow-board.png](../../port_mounts/persona-mc-tina-hair-round10/pinned-hair-budget-selfshadow-board.png)
  — 1024×1024, top: 20k / 68k, bottom: 20k+H06 / 68k+H06; sha256 `be864012…ca4b4`.
- [hair_metrics.json](../../port_mounts/persona-mc-tina-hair-round10/hair_metrics.json)
  (combined four variants) — committed copy:
  [docs/persona/research/hair-round10-metrics.json](research/hair-round10-metrics.json).
- Inputs: `pinned-face-front-0k-baseline.png` (sha 0b0e15a4…), `…-20k-budget.png`
  (sha 778fb9bd…), `…-68k.png` (sha 5126a90a…), `…-20k-h06.png` (sha 1a2fa363…),
  `…-68k-h06.png` (sha f01524c9…); Logs and `/usr/bin/time -l` receipts sit beside them.

### Cost receipt

| run | wall (single run) | maximum resident set | peak memory footprint |
| --- | ---: | ---: | ---: |
| 20k | 38.14 s (an earlier run: 20.7 s) | not measured | not measured |
| 68,005 | 30.45 s | 693,665,792 B | 3,153,938,712 B |
| 68,005 + H06 | 31.95 s | 1,106,313,216 B | 3,161,114,832 B |

`preview_ms` is a single-run render-call measurement and was noisy across
re-runs (20k default: 1318.2 and 1053.8 ms; 20k+H06: 2189.7 and 1336.9 ms).
`capture_wall_ms` includes source load and is dominated by it.

---

## 3. H06 — authored self-shadow, wired but gate failed

Wiring (in `source_intake.rs`, only when `--hair-self-shadow`):
`HairVolumeVoxelGrid::from_strands(&strands, [32,32,32], 0.016, 2.0, 0.0)`
is built from the strands actually drawn and passed as
`with_hero_strands(strands, Some(volume))`; `persona_gpu.rs` then calls
`upload_voxel_grid(device, queue, grid, key_dir)` and the existing
`sample_hair_self_shadow` Beer-Lambert march consumes it. Before this pass the
authored Studio path passed `None` and never uploaded density.

Log receipts: `Authored groom volume · 32x32x32 · max density 7.335 · 1343.3 ms`
(20k) and `… max density 25.342 · 3242.3 ms` (68k). Volume build is outside
`preview_ms`.

| metric | 20k default | 20k + H06 | 68k default | 68k + H06 |
| --- | ---: | ---: | ---: | ---: |
| hair_mask_px | 30,918 | 30,927 | 36,268 | 36,279 |
| mean_lab_l | 27.5089 | 24.8596 | 21.2856 | 17.3345 |
| mean_chroma_ab | 21.9633 | 19.2092 | 16.6524 | 12.7820 |
| luma_p50 | 0.028983 | 0.024039 | 0.021410 | 0.016330 |
| luma_p95 | 0.269292 | 0.267026 | 0.239065 | 0.232667 |
| **spec_ratio** | **9.291** | **11.108** | **11.166** | **14.247** |
| hairline_arc_frac | 0.494845 | 0.494845 | 0.649485 | 0.649485 |
| hf_luma_energy | 0.006511 | 0.005834 | 0.005244 | 0.003897 |
| preview_ms | 1318.2 | 2189.7 | 2590.3 | 2998.4 |

**Gate result: FAIL / not promoted.** The H06 volume darkens the hair mask
(−9.6 % L\* at 20k, −18.6 % at 68k), cuts chroma 12.5 % / 23.2 %, but
**raises** spec p95/p50 +19.6 % / +27.6 % instead of the required decrease
(the proposed gate was ≥ 20 % toward the reference). Hairline and mask size are
unchanged; it added 3.2 s volume build at 68k. It is therefore behind the
opt-in `--hair-self-shadow` flag; default captures are bit-identical to Round 9.
`--hair-self-shadow` reproduces the H06 capture hash `1a2fa363…` exactly.

Next H06 options: attenuate the density like the hair-card preview did
(`attenuation 0.40`), lower `sigma`, and/or use the deep-opacity map path
(H06 in the research). None of that is done here.

---

## 4. Tests run

| Command | Result |
| --- | --- |
| `cargo check --locked -q -p foreplay-editor --bin foreplay-editor` | exit 0 |
| `cargo test --locked -q -p foreplay-editor --lib authored_strand_budget_defaults` | 1 passed, 0 failed (210 filtered out) |
| `cargo test --locked -q -p foreplay-editor --bin foreplay-editor flag_tests` | 5 passed, 0 failed (2 filtered out) |
| `cargo test --locked -q -p foreplay-persona --lib authored_groom` | 2 passed, 0 failed (218 filtered out) |

Determinism checks re-run after the flag gating:
`--strand-budget 20000` → PNG sha `778fb9bd…` (== Round 9 `pinned/face-front.png`);
`--strand-budget 20000 --hair-self-shadow` → PNG sha `1a2fa363…` (== the H06 capture).

---

## 5. Reproduce

```sh
SRC="/Users/xmacbookm5/Projects/persona/metahuman/MC Tina - Persona Wardrobe Fit Study/Tina.persona.json"
OUT=port_mounts/persona-mc-tina-hair-round10

# 1) groomless reference (budget 0), 20k, 68k, and 68k with the H06 volume
target/debug/foreplay-editor --persona-source "$SRC" "$OUT/pinned-face-front-0k-baseline.png" front head --strand-budget 0
target/debug/foreplay-editor --persona-source "$SRC" "$OUT/pinned-face-front-20k-budget.png" front head --strand-budget 20000
target/debug/foreplay-editor --persona-source "$SRC" "$OUT/pinned-face-front-68k.png" front head --strand-budget 68005
target/debug/foreplay-editor --persona-source "$SRC" "$OUT/pinned-face-front-68k-h06.png" front head --strand-budget 68005 --hair-self-shadow

# 2) metrics (repeat per variant; captures must be new paths: File::create_new)
cargo run --locked -q -p foreplay-render --example persona_hair_metrics -- \
  --groomed "$OUT/pinned-face-front-68k.png" \
  --baseline "$OUT/pinned-face-front-0k-baseline.png" \
  --log "$OUT/pinned-face-front-68k.log" \
  --out "$OUT/hair_metrics_68k.json"

# 3) board
ffmpeg -i "$OUT/pinned-face-front-20k-budget.png" -i "$OUT/pinned-face-front-68k.png" \
  -filter_complex hstack=inputs=2 "$OUT/pinned-hair-20k-vs-68k-board.png"
```

`hair_metrics.json` fields are defined in
[hair-research.md §2](research/hair-research.md): the hair mask is
`any RGB channel differs from the same-frame groomless render by > 2/255`;
chroma is CIELAB a\*, b\* and `C = sqrt(a*²+b*²)`; `spec_ratio` is linear-luminance
p95/p50; `hairline_arc_frac` is coverage of a fixed 97-sample ellipse hugging the
20k hairline (centre (256,236), radii (66,81), 215°–325°); `hf_luma_energy` is
mean squared 1-px Laplacian of linear luminance. `hairline_arc_frac` is a
coverage fraction over a fixed geometric arc, not a boundary-continuity verdict:
a continuous hairline can still cover only part of the arc sample.

---

## 6. Honest residual

- **No UE comparison was re-shot at 68,005.** The gain is measured against the
  20k Studio capture and the groomless reference only. "Thinner" is now known
  to be partly a 29.41 % sampling artifact, but nothing here proves the 68k
  look matches UE.
- **Self-shadow (H06) fails its gate** and is opt-in. Its density
  (max 7.3 / 25.3) is not tuned; the hair-card preview applied a 0.40
  attenuation. Possibly the volume is too opaque; not tested.
- **The shine ratio does not improve at full density** (+20 %); the redder/hue
  question (fixed melanin 0.83/0.23, per-vertex colour collapse) was not
  touched — P0 H02/H19 remain open.
- **No cards, no physics, no LOD for arbitrary styles, no authored groom
  editor.** No held-out style, no animation, no other camera: single 512² front
  view, one groom, one pose.
- The H06 volume was wired only in the Studio `persona_gpu.rs` dispatch
  (`hero_hair_voxel_grid`). The unified `UnifiedAuthoredGroomDraw` path used by
  Player still builds its empty 4³ bounds grid and never calls
  `upload_voxel_grid`; that remains open. Player's curve budget is still 8,000
  (`PLAYER_GROOM_CURVES`); only the Studio CLI captures were re-shot here.
- The metrics harness uses fixed geometry for the hairline arc and a single
  baseline; the values are reproducible, not a validated perceptual metric.
- Timing is single-run and noisy.
