# Round 23 — should H06 self-shadow become the shared authored-groom default?

**Decision: NO — H06 stays opt-in** (`--hair-self-shadow` in Studio,
`FOREPLAY_PLAYER_AUTHORED_GROOM_SELF_SHADOW=1` in Player). It is not *clearly*
better: it improves spec on all six style×runtime cases and chroma on five of
six, but it **brightens the buns** (Studio High L\* +13.7 %, Low +6.4 %; Player
High +5.7 %, Low +3.1 %) — moving away from the UE reference lightness (~19.4) —
and adds a 32³ volume build (1.2–3.9 s Studio) plus Player wall/RSS cost.
Default renders/hashes are unchanged. **No parity claim.**

Metrics/deltas/hashes: [hair-round23-metrics.json](research/hair-round23-metrics.json).
Board: `port_mounts/persona-mc-tina-hair-round23/pinned-hair-r23-default-decision-board.png`
(copy of the normalized 3-style Studio board, sha `365f6e2a…`, left no-shadow /
right H06).

---

## 1. Evidence (normalized H06 rule, all three styles, Studio and Player)

| runtime · style | spec p95/p50 | a\* | chroma | L\* | mask | hairline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Studio Wavy | 8.252→**7.583** (−8.1 %) | 11.70→13.81 | 20.19→23.69 | 22.96→23.42 (+2.0 %) | 35,362→35,459 | 63/97 = |
| Studio High Bun | 4.759→**3.934** (−17.3 %) | 14.75→15.30 | 19.68→20.73 | 20.38→**23.17 (+13.7 %)** | 29,098→29,091 | 0/97 arc*, y=144 = |
| Studio Low Bun | 6.013→**5.210** (−13.4 %) | 15.15→15.06 (−0.6 %) | 20.71→20.80 | 22.21→**23.63 (+6.4 %)** | 17,650→17,651 | 0/97 arc*, y=144 = |
| Player Wavy | 1.525→**1.424** (−6.6 %) | 7.78→8.49 | 13.94→16.50 | 44.11→44.33 (+0.5 %) | 27,663→27,640 | n/a |
| Player High Bun | 1.446→**1.270** (−12.2 %) | 11.74→13.07 | 14.60→16.72 | 43.90→**46.41 (+5.7 %)** | 14,127→14,124 | n/a |
| Player Low Bun | 1.499→**1.428** (−4.8 %) | 11.66→12.22 | 14.61→15.40 | 42.77→**44.10 (+3.1 %)** | 8,531→8,529 | n/a |

\*buns: the fixed wavy hairline arc is not applicable; the Round-16 centre-column
hairline boundary y=144 is unchanged by H06 (and the bun arc reads 0 both ways).

- **Spec:** improved in all six (4.8 %–17.3 %).
- **Chroma/a\*:** improved in five of six (Studio Low a\* −0.6 % = noise);
  Wavy 18 %, Player Wavy 18 %, High 14.5 %/11.4 %.
- **Mask:** within ±0.3 % everywhere. **Hairline:** unchanged.
- **Lightness (the cost):** buns brighten: Studio High +13.7 %, Low +6.4 %;
  Player High +5.7 %, Low +3.1 %; wavy +2.0 % (Studio) / +0.5 % (Player). UE
  directional ROI L\*\~19.4 vs Studio wavy 23.4 — brightening moves further away.
  So H06 is not a clean win.

### Hashes (no-shadow → H06)
- Studio: Wavy `d21635aa…` → `2a9c2554…`; High Bun `9db3545e…` → `5a94bd8b…`;
  Low Bun `17296539…` → `bd084e8d…`.
- Player (neutral `Player - Neutral.png`): Wavy `e957b146…` → `9caaa4f2…`;
  High Bun `c4ff2011…` → `07136283…`; Low Bun `0545b215…` → `68dcac5a…`.
- Defaults: Studio `d21635aa…`, Player `e957b146…` unchanged (no code change
  this round).

### Cost
- Studio volume build (32³, logged): wavy 2.34–3.95 s; High Bun 1.20–1.75 s;
  Low Bun 1.20–1.27 s; + 32³ density texture (≈262 KB) + raymarch samples.
- Player wavy (this round, `/usr/bin/time -l`): no-shadow 14.43 s / max RSS
  1.09 GB vs H06 19.83 s / 1.72 GB (R19 capture) → +37 % time, +58 % RSS for
  the opt-in path.

## 2. Recommendation

Leave H06 opt-in. If it is ever promoted, first make the fill lightness-neutral
on the buns (e.g. reduce the fill gain / compensate exposure per style) and
re-check all six cases; that is not done here. No default change, no opt-out
flag needed (there is no default H06 to opt out of; `--hair-self-shadow` /
Player env remain the opt-in).

## 3. Tests / docs

- New guard test `h06_self_shadow_stays_opt_in_by_default` (editor bin):
  `--hair-self-shadow` absent by default and the default look carries no
  shadow overrides. `cargo test -p foreplay-editor --bin foreplay-editor` →
  **12 passed** (was 11).
- No other code change. Prior suites unchanged: persona authored_groom 6,
  render authored_grooms 4, hair GPU 7, Player groom 4, source_intake 10/3
  ignored.
- Docs: this file, `research/hair-round23-metrics.json`; cross-linked in
  hair-research / status.
