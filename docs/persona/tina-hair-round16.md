# Round 16 — ROUND15 look on the original coiled-bun variants (High Bun / Low Bun)

**Status:** the shared **ROUND15 look** (melanin .93, redness .60, tint 1/.85/.72,
rough .55/.75, dual 2.25) and the **all-curve default** were evaluated on two
more MC Tina-fitted styles: our original **Hair Variants coiled buns** from the
repaired clearance study — **High Bun** and **Low Bun**, **24,576 curves each**
(`AUTHORED_GROOM_ALL_CURVES` = every curve; here 24,576, not 68,005). No look
override was needed and no break was found: hairline boundary unchanged,
coverage flat, chroma up. **No parity claim.**

Artifacts: [hair-round16-metrics.json](research/hair-round16-metrics.json),
[round14-vs-round15 board](../../port_mounts/persona-mc-tina-hair-round16/pinned-hair-r16-buns-round14-vs-round15-board.png),
[coverage board](../../port_mounts/persona-mc-tina-hair-round16/pinned-hair-r16-buns-coverage-board.png).

---

## 1. Styles and what was checked

| style | source | curves | packed segments |
| --- | --- | ---: | ---: |
| High Bun | `MC Tina - Persona Original Bun Clearance Study/Tina - High Bun.persona.json` | 24,576 | 2,947,358 |
| Low Bun | `.../Tina - Low Bun.persona.json` | 24,576 | 2,943,150 |

- **Scalp binding:** render log `Authored groom · 24576 rendered curves · 24576
  packed · 24576 pinned roots` for both. Re-ran the study's
  `Verification/verify_package.py` (exit 0): `high: 37 curve body edits,
  identical attachments and source, zero rest crossings. low: 91 curve body
  edits, identical attachments and source, zero rest crossings.` Existing pose
  receipt: all 24,576 roots sampled, 24,560 move >1 mm under the neck clip, max
  26.839 mm, return error 0 (the Round-16 render is rest pose, same as the
  wavy captures).
- **Hairline:** the fixed 97-sample MessyWavy arc reads **0/97 for both buns**
  (before and after) — it is a wavy-specific arc and the pulled-back bun
  hairline is higher. Style-appropriate proxy: the centre column (x=256)
  hair-mask top run ends at **y=144** for High and Low at both ROUND14 and
  ROUND15 (unchanged); MessyWavy's centre column ends at y=172. No scalp gap.
- **Coverage:** mask px 29,098 (High, 11.10 %) / 17,650 (Low, 6.73 %) — flat vs
  ROUND14 (29,099 / 17,649). Geometry/segments identical.
- **Look:** ROUND15 raises a* on both buns (table below); they land at
  a* 14.75 / 15.15 — around the UE directional ROI value (15.36) — with chroma
  19.68 / 20.71.

## 2. Before/after (ROUND14 → ROUND15), same camera, 512²

| metric | High R14 | High R15 | Δ | Low R14 | Low R15 | Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| hair_mask_px | 29,099 | 29,098 | −0.00 % | 17,649 | 17,650 | +0.01 % |
| mean_lab_l | 20.549 | 20.378 | −0.83 % | 22.159 | 22.208 | +0.22 % |
| mean_lab_a | 14.074 | **14.745** | **+4.77 %** | 14.201 | **15.153** | **+6.71 %** |
| mean_lab_b | 12.526 | 12.398 | −1.03 % | 13.073 | 13.260 | +1.43 % |
| mean_chroma_ab | 19.224 | **19.680** | +2.37 % | 19.864 | **20.714** | +4.28 % |
| luma p50 / p95 | .03128/.14450 | .03013/.14338 | | .02956/.17822 | .02934/.17638 | |
| spec p95/p50 | 4.6197 | 4.7593 | **+3.02 %** | 6.0285 | 6.0126 | −0.26 % |
| hf_luma_energy | .001395 | .001383 | −0.85 % | .002104 | .002104 | ~0 |
| hairline arc (wavy arc) | 0/97 | 0/97 | n/a — see §1 | 0/97 | 0/97 | n/a |
| hairline boundary y (x=256) | 144 | 144 | unchanged | 144 | 144 | unchanged |

ROUND15 is a net improvement on both buns: a* +4.8 % / +6.7 %, chroma +2.4 % /
+4.3 %, coverage and hairline unchanged. **High Bun spec ratio rises 4.62 →
4.76 (+3.0 %)** — small, absolute level is well below MessyWavy's 8.25; flagged
as the one watch item, not a break. Low Bun spec is flat (−0.26 %).

## 3. Why the buns are already chromatic (generalised look note)

The shared look is applied identically (same `tint_strands`, same dual weight).
The chroma difference is in the **source PGDRAW tints**:

| PGDRAW per-strand tint mean (linear RGB) | mean | min | max |
| --- | --- | --- | --- |
| MessyWavy (68,005) | (.4413, .4413, .4413) **grey** | 0 | .5 |
| High / Low Bun (24,576) | (.2389, .1037, .0408) **warm** | (.135, .057, .022) | (.589, .275, .111) |

So with one shared ROUND15 look the buns naturally land near the UE a* (~15)
while grey-tint MessyWavy stays at 11.7. **Do not add a per-style look
override**: the shared look is fine on all three styles; any future
"generalised chroma target" should be expressed relative to the source tint
(after `tint_strands`), not as one absolute a* target for every groom.
This is the proposal if a style ever breaks: normalise per-source-tint, or
apply a tint-multiplier only (no per-groom melanin/dual change) — not needed now.

## 4. Tests / reproduction

New unit test (`foreplay-persona`):
`round15_look_scales_chromatic_source_tint_without_changing_hue` — a bun-like
warm tint (0.2389, 0.1037, 0.0408) is scaled by ROUND15's 1/.85/.72 without
being replaced by a grey value (asserts scaled channels and warmer ratio).
`cargo test -p foreplay-persona --lib authored_groom` → **5 passed** (was 4).
Other suites unchanged from Round 15: render authored_grooms 3, hair GPU 6,
Player groom 4, editor bin 11, source_intake 10/3 ignored.

```sh
BUN="/Users/xmacbookm5/Projects/persona/metahuman/MC Tina - Persona Original Bun Clearance Study"
OUT=port_mounts/persona-mc-tina-hair-round16
for s in High Low; do
  target/debug/foreplay-editor --persona-source "$BUN/Tina - $s Bun.persona.json" "$OUT/${s,,}-bun-r15.png" front head
  target/debug/foreplay-editor --persona-source "$BUN/Tina - $s Bun.persona.json" "$OUT/${s,,}-bun-r14.png" front head --hair-round14-look
  target/debug/foreplay-editor --persona-source "$BUN/Tina - $s Bun.persona.json" "$OUT/${s,,}-bun-base.png" front head --strand-budget 0
done
cargo run --locked -q -p foreplay-render --example persona_hair_metrics -- \
  --groomed "$OUT/high-bun-r15.png" --baseline "$OUT/high-bun-base.png" --log "$OUT/high-bun-r15.log" --out "$OUT/metrics-high-r15.json"
```

Boards:
- `pinned-hair-r16-buns-round14-vs-round15-board.png` (1024×1024; top High
  R14|R15, bottom Low R14|R15; sha `97cfb65a…`)
- `pinned-hair-r16-buns-coverage-board.png` (1536×512; Bald | High R15 | Low
  R15; sha `28d162ac…`)

## 5. Honest residual

- Not the UE source grooms: **High Ponytail / Dutch Braid** only have exported
  width/color/root-direction arrays in this workspace — no authored curve
  positions or binding sidecars were found, so they are not usable as full
  curves here. The evaluated second styles are our original Hair Variants
  coiled buns (repaired clearance version).
- No ROUND15 break; the only negative is High Bun spec +3.0 % (still 4.76).
- One 512² front view per style, rest pose, same camera; the fixed wavy
  hairline arc is not meaningful for buns (style proxy used).
- No code/default change: ROUND15 default and ROUND14/R12/legacy flags remain.
  No new flags. No parity claim.
