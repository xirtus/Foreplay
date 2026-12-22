# Round 14 — calibrated hue pass (ROUND14 default)

**Round 15 follow-up:** the default is now `AuthoredGroomLook::ROUND15` (ROUND14 + melanin .93 + dual_scatter_scale 2.25); `--hair-round14-look` reproduces this report's hash `63a83f0e…`. See [tina-hair-round15.md](tina-hair-round15.md).

**Status:** new default `AuthoredGroomLook::ROUND14` = Round-12 look with
**redness 0.24 → 0.60** and **tint 1 / 0.85 / 0.72** (linear RGB multiplier on
the per-strand tint). At 68,005 curves, same camera:

| metric | Round 12 default | Round 14 default | Δ |
| --- | ---: | ---: | ---: |
| mean_lab_a | 8.4959 | **10.3555** | **+21.9 %** |
| mean_chroma_ab | 17.2409 | **18.9659** | **+10.0 %** |
| mean_lab_b | 12.9355 | 13.8042 | +6.7 % |
| mean_lab_l | 22.7712 | 22.8959 | +0.55 % |
| **spec p95/p50** | **8.4392** | **8.3803** | **−0.70 %** |
| hairline arc | 63/97 | **63/97** | unchanged |
| hair_mask_px | 35,253 | 35,331 | +0.22 % |
| luma p50 / p95 | .026212 / .221207 | .026382 / .221092 | +0.65 % / −0.05 % |
| hf_luma_energy | .002418 | .002405 | −0.53 % |

PNG `63a83f0e…` (== `sweep-d6.png`). `--hair-round12-look` reproduces the
previous default `f96e6e03…`; `--hair-legacy-look` still reproduces Round 10
`5126a90a…`; `--strand-budget 20000 --hair-legacy-look` the Round 9 `778fb9bd…`.
Player uses the same shared default; `FOREPLAY_PLAYER_AUTHORED_GROOM_ROUND12=1`
reproduces the Round-13 Player PNG (`48ae2397…` Neutral). **No parity claim.**

---

## 1. Code (look-tint lever)

- [authored_groom.rs](../../crates/foreplay-persona/src/authored_groom.rs):
  `AuthoredGroomLook.tint_rgb: [f32; 3]` (`[1,1,1]` = no-op) + `tint_strands()`;
  new `ROUND14` const and `Default = ROUND14`; `ROUND12` stays as the previous
  default (redness .24, tint 1/1/1). `LEGACY` / `PLAYER_LEGACY` unchanged.
- [source_intake.rs](../../crates/foreplay-editor/src/persona_studio/source_intake.rs):
  applies the effective tint (`hair_look.tint_rgb` override, else default) to
  the posed strand tints after the look defaults are resolved; the log line now
  ends `· tint 1.000/0.850/0.720`. Per-vertex colour (`--hair-vertex-colour`)
  supplies exact per-vertex tints and is not multiplied by the look tint.
- [main.rs](../../crates/foreplay-editor/src/main.rs): `--hair-look` gains
  `tint=r/g/b` (slash-separated because `,` separates key=value pairs; rejects
  wrong arity / non-finite / negative). New `--hair-round12-look` flag
  (`hair_round12_look()`), usage updated.
- Player: default look = shared `AuthoredGroomLook::default()` (now ROUND14);
  `FOREPLAY_PLAYER_AUTHORED_GROOM_ROUND12=1` selects all curves + `ROUND12`;
  `FOREPLAY_PLAYER_AUTHORED_GROOM_LEGACY=1` still 8,000 curves +
  `PLAYER_LEGACY`. Player's groom draw calls `look.tint_strands(&mut strands)`
  before `UnifiedAuthoredGroomDraw`.
- No H05 change this round (hue/absorption pass chosen instead).

## 2. Sweep — 26 variants at 68,005 (bounded)

All with `--strand-budget 68005`, same camera, baseline Round-10 0k reference;
full params + metrics in [hair-round14-metrics.json](research/hair-round14-metrics.json)
(`sweeps.*`).

| variant | look | a* | chroma | L* | spec | hairline |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Round 12 default | .83/.24, tint 1/1/1 | 8.50 | 17.24 | 22.77 | 8.44 | 63/97 |
| t5 (tint-only) | tint 1/.75/.58 | 10.10 | 17.95 | 22.00 | 9.02 | 63/97 |
| c2 | mel .70, red .60, tint 1/.80/.65 | 11.15 | 21.44 | 25.64 | 6.28 | 61/97 |
| c6 | mel .65, red .80, tint 1/.80/.65 | 11.68 | 22.90 | 27.10 | 5.38 | 61/97 |
| d4 | .83/.90, tint 1/.85/.72 | 11.28 | 20.22 | 23.47 | 7.88 | 61/97 |
| d8 | .75/1.0, tint 1/.90/.82 | 11.35 | 21.95 | 25.76 | 6.18 | 61/97 |
| e1 | .83/.75, tint 1/.85/.72 | 10.79 | 19.57 | 23.17 | 8.13 | 62/97 |
| e2 | .83/.60, tint 1/.80/.65 | 10.71 | 19.11 | 22.74 | 8.48 | 63/97 |
| e5 | .85/.75, tint 1/.85/.72 | 10.68 | 19.11 | 22.68 | 8.52 | 63/97 |
| **d6 (adopted)** | **.83/.60, tint 1/.85/.72** | **10.36** | **18.97** | **22.90** | **8.38** | **63/97** |

Readings:
- Tint alone (t1–t6) is weak (a* ≤ 10.1) and costs spec (8.63–9.02); the warm
  multiplier mostly scales the transmitted/diffuse terms, the white R lobe is
  not scaled.
- Stronger combos (c1–c6, e1, d4, d8) reach a* 11.2–11.7 / chroma up to 22.9
  (equal to the UE ROI chroma) at lower spec (5.4–7.9) but **hairline falls to
  61–62/97**, a guard regression.
- **d6** is the only candidate with a meaningful a* gain while all guards hold:
  spec 8.439→8.380 (−0.70 %), hairline 63/97 unchanged, mask +78 px (+0.22 %),
  L* +0.55 %. e2/e5 gain slightly more a* but spec rises +0.46 / +0.98 %
  (rejected as "no spec regression"). -> ROUND14 = d6.
- Mask stays ~35.3k in all; no candidate changed topology/packed counts
  (6,094,372 segments, 585,059,712 B / 805,306,368 B).

### UE comparator (directional only)

Hand-chosen hair boxes on the Round-9 640 px tile (same as R12, not a segmented
mask; UE camera-only matched with its own lighting): UE **(19.38, 15.36,
16.97)**, Round-12 (20.81, 7.11, 11.41) → Round-14 (20.96, **9.19**, 12.41).
ROI a* +29 %; the mean-metric a* is 10.36 vs UE 15.36 — the gap is reduced but
**not closed**. No parity claim.

## 3. Player at ROUND14

Rebuilt the Player capture example; default now picks up ROUND14 via the shared
look (same 68,005 curves, tint applied in `PortableGroom::draw`).

- `player-round14`: neutral groom coverage 27,649 px (was 27,583 at ROUND12),
  posed 30,086, pose change 98,730, triangles 12,310,928, wall 11.87 s,
  max RSS 1,359,347,712 B, peak footprint 3,496,380,984 B (previous R13 run
  852 MB / 3.47 GB — RSS varies run to run; both fit).
- Player neutral metrics ROUND12 → ROUND14: mean a* **5.506 → 6.842 (+24.3 %)**,
  chroma **11.545 → 13.117 (+13.6 %)**, L* 44.441 → 44.463, spec ratio 1.575 →
  1.579 (+0.25 %), mask 27,583 → 27,649.
- changed px ROUND14 vs ROUND12 (Player neutral): **15,788 / 262,144 (6.02 %)**.
- `FOREPLAY_PLAYER_AUTHORED_GROOM_ROUND12=1` reproduces Round-13 Player
  `Player - Neutral.png` sha `48ae2397…` exactly.
- `FOREPLAY_PLAYER_AUTHORED_GROOM_LEGACY=1` (Round-13 env) unchanged.
- Player's absolute a* (6.84) is lower than Studio's (10.36): lighting/camera/
  tonemap still differ (Round 13 list). No parity.

## 4. Residual / what is still open

- **No H05 dual-scattering change** this round (hue pass chosen). The existing
  multi-scatter term is unchanged.
- UE chroma gap only partly closed: mean a* 8.50→10.36 vs UE ROI a* ~15.4.
  Further a* (c6 11.68, chroma 22.9) costs hairline (61/97) and was not adopted.
- Per-vertex colour is **not wired to Player**: the colour array is a Studio CLI
  file (`--hair-vertex-colour`), not a document/sidecar field; doing so would
  need a document format change. Left as Studio opt-in only.
- One groom (MessyWavy), one 512² front view, one light rig; UE ROI is rough
  and not pixel-aligned. `tint_rgb` scales only per-strand tints (not the
  per-vertex-colour path).
- Segment record / counts unchanged (96 B × 6,094,372; capacity 805,306,368 B).

## 5. Tests / reproduction

| Command | Result |
| --- | --- |
| `cargo test -p foreplay-persona --lib authored_groom` | 4 passed |
| `cargo test -p foreplay-render --lib authored_grooms::tests` | 3 passed |
| `cargo test -p foreplay-render --lib persona_hair_gpu::tests` | 6 passed |
| `cargo test -p foreplay-player --lib groom` | 3 passed |
| `cargo test -p foreplay-editor --bin foreplay-editor` | 10 passed |
| `cargo test -p foreplay-editor --lib source_intake::tests` | 10 passed, 3 ignored |
| flag/hash checks | default == sweep-d6; `--hair-round12-look` == R12; `--hair-legacy-look` == R10; Player ROUND12 env == R13 Player |

```sh
SRC="/Users/xmacbookm5/Projects/persona/metahuman/MC Tina - Persona Wardrobe Fit Study/Tina.persona.json"
OUT=port_mounts/persona-mc-tina-hair-round14
target/debug/foreplay-editor --persona-source "$SRC" "$OUT/studio-default.png" front head        # ROUND14
target/debug/foreplay-editor --persona-source "$SRC" "$OUT/studio-round12-look.png" front head --hair-round12-look
target/debug/foreplay-editor --persona-source "$SRC" "$OUT/studio-legacy-look.png" front head --hair-legacy-look
target/debug/foreplay-editor --persona-source "$SRC" "$OUT/sweep-d6.png" front head --strand-budget 68005 \
  --hair-look melanin=0.83,redness=0.60,tint=1/0.85/0.72

STUDY="/Users/xmacbookm5/Projects/persona/metahuman/MC Tina - Persona Player Strand Study"
target/debug/examples/persona_authored_groom_capture "$STUDY/Scene.fscn" "$STUDY/No Groom.fscn" "$OUT/player-round14"
FOREPLAY_PLAYER_AUTHORED_GROOM_ROUND12=1 target/debug/examples/persona_authored_groom_capture \
  "$STUDY/Scene.fscn" "$STUDY/No Groom.fscn" "$OUT/player-round12"
```

Boards: [pinned-hair-r14-round12-vs-hue-board.png](../../port_mounts/persona-mc-tina-hair-round14/pinned-hair-r14-round12-vs-hue-board.png)
(1024×512, left R12 right R14), [pinned-hair-r14-hue-sweep-board.png](../../port_mounts/persona-mc-tina-hair-round14/pinned-hair-r14-hue-sweep-board.png)
(1024×1024: R12 / d6 / c2 / e2). Metrics: [hair-round14-metrics.json](research/hair-round14-metrics.json).
