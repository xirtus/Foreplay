# Round 43 — persistent authored-groom render configuration (G5-2 slice)

**Status: persistence gap partially closed; G5-2 still NOT a pass.** Added a
persisted `render_config` to `CharacterGroomReceipt`: strand-LOD subdivision
(authored setting, 1..=4) plus **explicit authored-default placeholders**
`cards_enabled=false` / `physics_enabled=false`. No source data is claimed for
cards or physics; setting them true records intent only and has no renderer
effect. Authored colour is the existing per-strand `tint` in the hash-pinned
`.pgdraw` packet.

## Schema

`super_persona::GroomRenderConfig` (`crates/super-persona/src/character/groom.rs`):

```json
"render_config": {
  "strand_lod_subdivisions": 2,
  "cards_enabled": false,
  "physics_enabled": false
}
```

- defaults: subdivisions 2 (Studio default); cards false; physics false.
- `strand_lod_subdivisions` validated 1..=4 (0 or 5 rejected by
  `with_render_config`); 1 = Round-24 compact Studio tier (half the segments),
  2 = default.
- `render_config` is `#[serde(default)]` on `CharacterGroomReceipt` so legacy
  documents without the field deserialize to the defaults (round-26 receipts
  remain valid). `render_config()` accessor + `with_render_config(config)`
  builder return an updated receipt that goes through the existing
  `with_revised_authored_groom` / `SetCharacterAuthoredGroom` revision paths.
- `cards_enabled` / `physics_enabled` are labelled **authored defaults**, not
  recovered source data: a `.pgdraw` carries no card or simulation arrays.
  They persist, but true has no effect (no card/physics renderer exists).

## Studio honours the persisted strand LOD

`foreplay-editor` `source_intake::inspect_with_hair` reads
`document.authored_groom().render_config().strand_lod_subdivisions` when the
caller did not pass an explicit `--hair-look subdiv=N`; it sets
`hair_look.hero_subdivisions` and logs
`Authored groom strand LOD · {N} subdivisions (persisted render_config)`.
An explicit CLI look override still wins.

**Wrap state:** the super-persona schema change + test passed; the
foreplay-editor rebuild was still compiling in background at wrap (cargo
contention), so the persisted-LOD capture/log is NOT yet verified. Next: build
foreplay-editor, copy a persona doc adding `"render_config":
{"strand_lod_subdivisions":1,...}`, run `--persona-source … front head` and
check the log says `3047186 packed segments` (vs 6094372 default) plus the
'persisted render_config' line.

## Tests

`crates/super-persona/tests/character_document_groom.rs` →
`round43_groom_render_config_persists_and_survives_reopen`:
- default receipt `render_config` = (2, false, false);
- `with_render_config(1, false, false)` → serde JSON round-trip equals the
  document and the config survives;
- removing `render_config` from the JSON (legacy) → defaults to subdivisions 2;
- subdivisions 5 rejected;
- `SuperPersonaProgram::save` → `open` (reopen) returns the same document with
  subdivisions 1 and the persisted cards/physics placeholder flags.
`cargo test --locked -q -p super-persona --test character_document_groom` →
**3 passed**.

## Honest status of G5-2

- Persisted now: strand LOD subdivision, cards placeholder flag, physics
  placeholder flag, authored colour (per-strand tint already in the
  hash-pinned `.pgdraw`), widths, curves; all reopen-tested.
- Still absent: actual card geometry/atlas, actual groom simulation state,
  any source-recovered card/physics data. `cards_enabled=true` / `physics_enabled=true`
  have no effect. The no-hole fixed-camera validation is also still open →
  G5-2 remains FAIL, no G5 candidate.
