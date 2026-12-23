# G5-4 — Player runtime applies all 459 cloth offsets + tier-budget contact check (round 84)

**Status: closes the round-83 300/459 cloth-offset gap; all 459 receipt cloth
offsets are applied by the live generic Player loader. The receipt also applies
at the actual Player Near/Crowd/Impostor tier budgets. G5-4 remains a geometry
proxy, not an owner-accepted watertight-parity pass.**

## What changed (round 84)

- `foreplay-player/src/portable_persona/glb.rs`: `Part.cloth` is set from the
  authored source mesh name (`ChaosClothAsset_*` extras or `Tina *` node name),
  and `Staged.cloth_draws` records the cloth draw indices in source order
  (Tina top then shorts).
- `foreplay-player/src/portable_persona.rs`: `PersonaInstance` carries
  `cloth_draws`; `apply_contact_correction` concatenates every authored cloth
  draw's staged vertices in source order (top + shorts, 5,184 + 6,032 = 11,216,
  the receipt's global order), scales offsets by `Scalp.height`, and calls
  `ContactCorrectionReceipt::apply_to_cloth_positions` once. This is
  independent of a `persona_cloth_playback` sidecar.
- `contact_correction_report().cloth_offsets_applied == 459`,
  `cloth_offsets_skipped == 0`; the log line reports 459 applied, 0 skipped.
- The round-83 top-only cloth path / 300 applied / 159 skipped behavior is
  superseded.

## Tests (exact, final run)

```sh
cargo test -p foreplay-player --lib portable_persona::tests::contact_correction
# 2 passed; 0 failed; 0 ignored; 485 filtered out; finished in 92.80 s
cargo test -p foreplay-player --lib portable_persona -- --skip contact_correction
# 28 passed; 0 failed; 1 ignored; 458 filtered out
```

- Hair test (`contact_correction_receipt_applies_to_player_authored_groom_and_reopens`)
  now asserts 459 applied / 0 skipped on the reopened round-82 doc (no cloth
  playback) and adds actual tier-budget checks through
  `PortablePersonaScene::update_lod_tiers` + `groom_draw`:
  - Hero 68,005 → 124 hair / 1,000 root offsets
  - Near 34,002 → 32 hair / 600 root
  - Crowd 17,001 → 26 hair / 400 root
  - Impostor 0 → 0 hair / 0 root
  The stderr log lines carry the budget and applied counts; the report/log
  accessors see the same values.
- Cloth test (`contact_correction_applies_to_player_cloth_playback_and_survives_save_reopen`)
  now asserts report 459 applied / 0 skipped, 5,184 playback vertices, moves
  **short vertex 9063** (local index 9063−5184 in the shorts draw) versus the
  uncorrected baseline as well as top vertex 374, and after reopen/reload still
  reports 459/0. The temporary revision-1 document is removed after the test.

## Residual

- Tier-budget contact verification is counts/log on the generic Player scene
  path, not a new 1280×720 screenshot acceptance.
- G5-4 geometry-proxy result is not watertight parity; no combined hair+cloth
  pair intersection or screenshot acceptance was rerun this round.
