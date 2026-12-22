# G5-4 — persisted ContactCorrectionReceipt applied by the live Player runtime (round 83)

**Status: hair + cloth-playback (top draw) wired into `foreplay-player`'s
generic `PortablePersonaScene` path. Partial for the full top+shorts receipt:
the current single-draw cloth playback covers only the top (300 of 459 cloth
offsets); 159 shorts offsets are counted as skipped. G5-4 remains NOT PASS
(geometry proxy, not owner-accepted).**

## Load path (persisted document → Player)

`crates/foreplay-player/src/portable_persona.rs::load_instance` now reads
`document.authored_groom().and_then(|receipt| receipt.contact_correction())`
from the reopened `CharacterDocument` (no source mutation), then calls
`PersonaInstance::apply_contact_correction`.
This is the same persisted `GroomReceipt.contact_correction` field wired by
round 82 in `foreplay-editor/src/persona_studio/source_intake.rs`; the Player
path is independent and uses the same `ContactCorrectionReceipt` apply APIs.

- **Hair:** `PersonaInstance` sets the receipt on `groom::PortableGroom`.
  `PortableGroom::draw` calls
  `ContactCorrectionReceipt::apply_to_sampled_strands(&mut strands,
  source.curve_count())` after `strands_at_pose`, before the world transform.
  This maps the receipt's sampled-1000 stride index → source curve → the
  current tier rendered budget. Hero budget 68,005 applies 124 hair point
  offsets + 1,000 root offsets; the 0/partial budgets apply only curves present.
- **Cloth playback:** at load, `apply_contact_correction` applies the receipt's
  cloth offsets to the validated `persona_cloth_playback` draw's staged
  vertices (via `apply_to_cloth_positions` on a scaled receipt clone). The
  offset metres are divided by the groom normalization height (`Scalp.height`)
  because Player vertices are normalized `(p-center)/height`.
  Receipt cloth indices are global top+shorts order. The current single
  playback sidecar addresses the top draw (`draw_index 8`, 5,184 vertices);
  offsets `< 5,184` apply (300), and the remaining 159 shorts offsets are
  counted in `cloth_offsets_skipped` (not silently dropped).
- **Runtime count/log:** new public
  `PersonaInstance::contact_correction_report() ->
  Option<PersonaContactCorrectionReport>` and
  `contact_correction_log() -> Option<String>` expose receipt/applied counts
  (hair, root, cloth applied/skipped, rendered strands/budget, playback
  vertices). `PortableGroom::draw` also emits one `G5-4 contact correction · ...`
  stderr line per new rendered budget.

## Tests (exact)

```sh
cargo test -p foreplay-player --lib portable_persona::tests::contact_correction
# 2 passed; 0 failed; 0 ignored; 485 filtered out (110.55 s)
cargo test -p foreplay-player --lib portable_persona -- --skip contact_correction
# 28 passed; 0 failed; 1 ignored; 458 filtered out
```

1. `contact_correction_receipt_applies_to_player_authored_groom_and_reopens`
   — reopens the saved round-82 document (revision 1) from
   `port_mounts/persona-g6-1-matrix-round49/Tina.round82-contact.persona.json`;
   asserts receipt 124 hair / 1000 root / 459 cloth. Loads through the generic
   `PortablePersonaScene::load` scene reference, calls `draws` + `groom_draw`,
   and asserts report hair 124, root 1000, rendered strands 68005, budget
   68005, and the runtime log line.
2. `contact_correction_applies_to_player_cloth_playback_and_survives_save_reopen`
   — clones the g1 Tina document, attaches the same receipt through
   `GroomReceipt::with_contact_correction` / `with_revised_authored_groom`,
   saves a new temporary revision-1 document, loads it with
   `persona_cloth_playback = "g1_cloth_playback.fpcloth"`; asserts playback
   5,184 vertices, cloth applied 300, skipped 159; compares cloth playback
   draw vertex 374 against the uncorrected baseline (must move and stay
   finite); reopens the saved temporary document with `CharacterDocument::open`,
   confirms the receipt is still present, and reloads to the same 300/159
   counts.

## Residual / not claimed

- Only the top cloth draw has a playback sidecar; 159 shorts cloth offsets are
  skipped (report field + log), they are not applied to a static shorts draw.
- Hair apply is tested at Hero budget (68,005 → all 124/1,000 offsets present);
  no full tier-budget sweep with the receipt was re-run in this round.
- This is a geometry proxy correction, not a watertight-parity acceptance; no
  combined hair+cloth pair intersection or screenshot acceptance was rerun.
- The saved g1 test revision was a temporary file removed after the test. The
  checked-in round-82 document remains the persisted save/reopen fixture.
