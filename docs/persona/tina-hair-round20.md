# Round 20 — source-tint-derived H06 fill rule

**Status:** replaced the hand chroma scalar with a tint-saturation-derived rule
(shared helper, Studio + Player). In **Studio** the rule is guard-clean on all
three styles — spec below no-shadow, chroma preserved/improved, wavy unchanged
from Round 17. In the **Player** it works for wavy (hash unchanged from
Round 19) but on Player High Bun chroma regresses (a\* 11.74→10.74). So the rule
is Studio-clean, not yet Player-general. Default (no `--hair-self-shadow`)
unchanged. H06 stays opt-in. **No parity claim.**

Metrics: [hair-round20-metrics.json](research/hair-round20-metrics.json).
Board: [normalized 3-style](../../port_mounts/persona-mc-tina-hair-round20/pinned-hair-r20-normalized-3style-board.png)
(1024×1536: wavy / High / Low, left no-shadow, right normalized H06).

---

## 1. The rule (source-tint-derived)

`foreplay_persona::authored_groom::h06_shadow_normalization(mean_tint)`:

```
sat = (max(mean_tint) - min(mean_tint)) / max(mean_tint)   // HSV saturation, after tint_strands
r   = sat / H06_REFERENCE_TINT_SATURATION (0.28, wavy reference)
chroma retention = clamp(1 / r, 0, 1)
fill = 3.0 * r^0.75
(snap r to 1.0 when |r−1| < 0.01 to keep the Round-17 wavy state exact)
```

Mean tint after `tint_rgb` = 1/.85/.72: wavy (.4413,.3751,.3178) sat 0.28 → r
1.0 → fill 3.0, chroma 1.0 (Round-17 state); High/Low Bun
(.2389,.0881,.0294) sat 0.8769 → r 3.132 → **fill 7.063, chroma 0.319**.
Where used: Studio `source_intake` sets it by default for `--hair-self-shadow`
when no manual `shadow_fill` / `shadow_chroma` is given (`shadow_normalize`
key can force/disable); Player `PortableGroom::draw` + the unified pass use the
same helper. (Manual overrides still win: `shadow_fill`, `shadow_chroma`.)

## 2. Studio results at 68,005 (ROUND15 no-shadow baseline)

| style | spec no-shadow → H06 | a\* no-shadow → H06 | chroma | L\* | mask |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wavy (= Round 17 fill3 c1) | 8.252 → **7.583** | 11.700 → **13.815** | 20.19→23.69 | 22.96→23.42 | 35,362→35,459; hairline 63/97 |
| High Bun | 4.759 → **3.934** | 14.745 → **15.296** | 19.68→20.73 | 20.38→23.17 | 29,098→29,091 |
| Low Bun | 6.013 → **5.210** | 15.153 → **15.059** | 20.71→20.80 | 22.21→23.63 | 17,650→17,651 |

High Bun a\* lands essentially at the UE ROI value (15.36); Low Bun a\* −0.6 %
(within noise), chroma +0.4 %; spec is below baseline on all three; wavy hash
is byte-identical to Round 17 (`2a9c2554…`). **Remaining cost: lightness** —
buns get +13.7 % (High) / +6.4 % (Low) lighter; wavy +2 %. So the rule clears
spec+chroma but is not lightness-neutral. No per-style hand scalar anymore.

Bounded sweep behind the rule (full data in JSON): High f6.5/c.25 spec 4.270,
a\* 13.544; f7/c.25 3.992/13.742; f6.5/c.32 4.216/15.018; f7/c.32 3.944/15.281;
Low f6.5/c.25 5.511/14.148; f7/c.25 5.273/14.243; f6.5/c.32 5.456/14.909;
f7/c.32 5.252/15.050. The rule's (7.063, .319) lands between f7 c.32 and f6.5
c.32.

## 3. Player test of the rule

- Wavy: `FOREPLAY_PLAYER_AUTHORED_GROOM_SELF_SHADOW=1` with the shared helper →
  `Player - Neutral.png` sha 9caaa4f2… == Round 19 H06 hash (rule yields
  fill 3 / chroma 1 for wavy). Metrics unchanged from Round 19: spec
  1.525→1.424, a\* 7.780→8.485, chroma 13.94→16.50.
- High Bun Player (new run, `High Front.fscn` + `Bald Front.fscn` camera):
  no-shadow spec 1.446, a\* 11.740, chroma 14.60, L\* 43.90, mask 14,127 →
  H06 rule spec **1.267**, a\* **10.735 (−8.6 %)**, chroma **13.02 (−10.8 %)**,
  L\* 46.47 (+5.9 %), mask 14,120. Spec improves but **chroma regresses** on
  Player High Bun. Player has different lighting/tonemap from Studio; the
  Studio-tuned fill does not transfer to the bun there.
- Player H06 remains opt-in (env); wavy validated, buns not yet (needs a
  Player-side fill calibration or a lower fill for Player). Default Player
  unchanged (e957b146…).
- Also cleared `target/debug/incremental` (20 GB derived cache) again after a
  link failed on disk-full; disk back to ~18 GB.

## 4. Tests / reproduction

- new `round20_h06_shadow_normalization_follows_tint_saturation` in
  `foreplay-persona::authored_groom` tests: wavy tint → (3.0, 1.0); bun tint →
  (7.06, .319). `cargo test -p foreplay-persona --lib authored_groom` → 6 passed.
- Existing suites re-run: render persona_hair_gpu 7, authored_grooms 4,
  editor bin 11, source_intake 10/3 ignored, Player groom 4.
- Reproduce: `--hair-self-shadow` (no manual fill/chroma) now derives the rule;
  add `shadow_normalize=0` or explicit fill/chroma to override; Player env as
  above.

## 5. Honest residual

- Rule is source-tint-derived (saturation ratio), no hand scalar. Studio-clean
  across wavy/High/Low for spec + chroma, but lightness rises on buns (+6–14 %)
  — not a clean appearance win; a lightness-neutral variant remains open.
- Player High Bun chroma regression means the rule is not yet globally
  validated; Player H06 stays wavy-only in practice.
- Single 512² front view per style, rest pose; UE ROI is a rough directional
  comparison; no parity claim.
