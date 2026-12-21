# 2026-12-20T22-27-03Z_persona_pinned_glb_and_groom_recovery

- **Timestamp:** `2026-12-20T22:27:03Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `rust-persona`
- **Verifier:** `PASS` via `CARGO_TARGET_DIR=/tmp/persona-offline-wizard.xJd8U2/build-target cargo test --offline --locked -p super-persona --test character_document --jobs 2` (repaired=True)

## Task
Keep Persona character pins portable and detect missing or altered authored groom files before reopening a scene.

## Context
Foreplay super-persona character document and Foreplay Player. Real Tina and cast data remain local.

## Trajectory
### Turn 1
**Action:**
```
Sample the previous native Player loading the installed cast export
```
**Observation:**
```
The sample showed PortablePersonaScene::load doing a second digest through foreplay_assets::fernbank_cook::sha256_hex after verifying the character document. The previous Player later completed three ticks on the relocated cast with two exact source pins.
```

### Turn 2
**Action:**
```
Edit crates/super-persona/src/character.rs and crates/foreplay-player/src/portable_persona.rs
```
**Observation:**
```
Player now reads the bounded GLB, validates its preamble and SHA-256 against the pinned document, and passes that same buffer to the decoder.
```

### Turn 3
**Action:**
```
CARGO_TARGET_DIR=/tmp/persona-offline-wizard.xJd8U2/build-target cargo test --offline --locked -p super-persona --test character_document --jobs 2
```
**Observation:**
```
First test asserted SourceChanged after it had made the tiny source GLB invalid JSON. Changed the fixture to a valid, same-size edit. The four pre-groom character document tests then passed.
```

### Turn 4
**Action:**
```
Edit crates/super-persona/src/character/groom.rs and extend character_document.rs tests
```
**Observation:**
```
The Editor scene pin resolver and the Player source reader now stream the two portable groom files through the published receipts. The new test copies and moves a pinned revision, removes the binding and changes an equal-size curve payload, then restores both.
```

### Turn 5
**Action:**
```
CARGO_TARGET_DIR=/tmp/persona-offline-wizard.xJd8U2/build-target cargo test --offline --locked -p foreplay-player portable_persona --jobs 2
```
**Observation:**
```
The first full Player attempt hit mismatched shared terrain work. A retry passed terrain and reached concurrent physics edits, then failed because its loaded Cargo graph lacked the new base64 dependency. The newest workspace manifest and lock include it. No terrain or physics files were edited in this task.
```

### Turn 6
**Action:**
```
Run the installed Persona Studio Cast Preview ForeplaySandbox --persona-export-portable with the MC Tina authored groom scene, then move the export
```
**Observation:**
```
The installed Editor exported the 11,230,744-byte Tina GLB, the 2,448,228-byte MessyWavy binding and the 54,467,444-byte curve payload. Every moved file matched the exact published digest. The older Player binary rejected the new authored_groom field. It supplied a baseline only.
```

### Turn 7
**Action:**
```
CARGO_TARGET_DIR=/tmp/persona-offline-wizard.xJd8U2/build-target cargo test --offline --locked -p super-persona --test character_document --jobs 2
```
**Observation:**
```
Five passed and zero failed after the final character document and groom edits, including exact snapshot loading, revisions, invalid inputs, concurrent publication, and both attachment failure cases.
```

### Turn 8
**Action:**
```
Build a scratch rustc probe against the same super-persona library and run it on the moved exact Tina export
```
**Observation:**
```
Both production resolver functions accepted revision 0, rejected a missing MessyWavy.pgbind, rejected a same-size one-byte change to MessyWavy.pgdraw, and accepted the restored copy. The renderer-decoder bytes matched the verified source. The user source project was untouched.
```

### Turn 9
**Action:**
```
Compare original and derived glTF accessor views and decoded body maps with uv run --offline --with pillow --with numpy
```
**Observation:**
```
Bodybuilder, Lean Athletic and Pregnant source POSITION, NORMAL, TEXCOORD_0 and indices matched byte for byte. All three adapted the original-layout maps. Pregnancy base color and normal were reduced from 4096 to 2048 in the derivative. The observations do not establish full Humanoit skin transfer.
```

## Verifier Notes
Exact moved Tina sidecars were exercised separately through both production document functions. Complete Player rerender pending the workspace build.
