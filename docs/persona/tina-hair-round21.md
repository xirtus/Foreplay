# Round 21 — Player H06 normalisation fix (all three styles)

**Status:** the Round-20 source-tint rule was Studio-calibrated and regressed
chroma on the **Player** buns (High a\* 11.74→10.74, Low 11.66→10.84). The
Player now uses the **same tint-saturation ratio with a stronger chroma
retention** — `chroma = sqrt(1/r)` instead of Studio's `1/r` (fill unchanged).
Player H06 (env, opt-in) now clears spec and chroma on Wavy, High Bun and Low
Bun. Wavy Player behavior/hash unchanged. Default unchanged. No parity claim.

Metrics: [hair-round21-metrics.json](research/hair-round21-metrics.json).
Board: [Player all-3](../../port_mounts/persona-mc-tina-hair-round21/pinned-hair-r21-player-h06-all3-board.png)
(1024×1536: wavy / High / Low; left no-shadow, right H06).

---

## 1. Diagnosis

Round 20 Studio rule: `r = sat(mean tint)/0.28; fill = 3·r^0.75; chroma = 1/r`
(buns → fill 7.063, chroma 0.319; wavy → 3, 1). On the Player:

- High Bun, fill 7.063: chroma retention .319 → a\* 11.74→10.74 (chroma −10.8 %);
  .5 → a\* 12.49 / chroma 15.72; .75 → 14.64 / 19.69; 1.0 → 16.51 / 24.40.
  All at the same fill; spec stays ~1.27.
- Low Bun: .319 → a\* 11.66→10.84 (chroma 14.61→13.30); .5 → 11.86 / 14.84.

So the Player needed less chroma reduction — its lighting/tonemap is flatter
than Studio's (Player no-shadow chroma is already lower: High 14.60 vs Studio
19.68). The fill/self-shadow numbers transfer; the chroma-retention exponent
did not.

## 2. Fix

Player only (`PortableGroom::draw` after `h06_shadow_normalization(mean_tint)`):
`chroma = chroma.sqrt()` (so buns get √0.319 = **0.565**; wavy chroma is 1 →
unaffected). Fill stays `3·r^0.75` = 7.063 for buns / 3 for wavy. Same source-tint
ratio, just the Player exponent. Optional env overrides added for the sweep:
`FOREPLAY_PLAYER_AUTHORED_GROOM_SELF_SHADOW_FILL`, `…_CHROMA`.

## 3. Player results — all three styles (512², H06 env on, opt-in)

| style | metric | no-shadow | H06 (rule) | Δ |
| --- | --- | ---: | ---: | ---: |
| Wavy (68,005) | spec | 1.525 | 1.424 | −6.6 % |
| | a\* / chroma | 7.780 / 13.944 | 8.485 / 16.503 | +9.1 % / +18.3 % |
| High Bun (24,576) | spec | 1.4459 | **1.2699** | −12.2 % |
| | a\* | 11.7398 | **13.0731** | +11.4 % |
| | chroma | 14.6015 | **16.7188** | +14.5 % |
| | L\* | 43.9001 | 46.4060 | +5.7 % |
| | mask | 14,127 | 14,124 | −0.02 % |
| Low Bun (24,576) | spec | 1.4994 | **1.4279** | −4.8 % |
| | a\* | 11.6619 | **12.2205** | +4.8 % |
| | chroma | 14.6117 | **15.3967** | +5.4 % |
| | L\* | 42.7697 | 44.0951 | +3.1 % |
| | mask | 8,531 | 8,529 | −0.02 % |

- Wavy Player H06 hash **9caaa4f2…** == Round-19/20 H06 (unchanged).
- Player default (no env) hash **e957b146…** unchanged (round 19 default).
- Player High sweep at fill 7.063: c .319 → 10.74 (old regress), .5 → 12.49,
  .75 → 14.64, 1.0 → 16.51; sqrt(0.319)=.565 lands between .5 and .75.
- Studio behavior unchanged from Round 20 (its rule `1/r` still passes on all
  three; no Studio edits this round).

## 4. Tests / docs

- Player: `cargo test -p foreplay-player --lib groom` → 4 passed; player example
  rebuilt; captures above.
- Round-20 helper test remains (persona authored_groom 6 passed).
- Reproduce: `FOREPLAY_PLAYER_AUTHORED_GROOM_SELF_SHADOW=1` with the Player
  capture (`Scene.fscn`/`No Groom.fscn` for wavy; `High/Low Front.fscn` +
  `Bald Front.fscn` for the buns).

## 5. Honest residual

- Player chroma exponent (√) is a Player-side calibration of the same
  source-tint ratio, not a single universal exponent: Studio uses 1/r, Player
  uses sqrt(1/r) — documented difference, no parity claim.
- Lightness still rises on Player buns (+5.7 % High, +3.1 % Low) and wavy is
  unchanged from Round 19 (L\* +0.5 %).
- One 512² front view per style; Player uses its scene camera/light rig, hence
  its absolute numbers differ from Studio. H06 stays opt-in (env).
