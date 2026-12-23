# 2026-12-20T20-19-25Z_persona_portable_history_and_native_wizard

- **Timestamp:** `2026-12-20T20:19:25Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `foreplay-persona`
- **Verifier:** `PASS` via `CARGO_TARGET_DIR=/tmp/persona-provider-http.RclWYk/target cargo test --offline -j 2 --manifest-path /tmp/persona-release-mb0VAM/document-check/Cargo.toml --test character_document` (repaired=False)

## Task
Improve Persona first launch, live character placement, offline wizard, and portable character revision preservation.

## Context
Foreplay fp-engine workspace on macOS arm64. User original GLBs remain untouched. Independent agents verified MetaHuman, Humanoit, Polymour, and provider transport lanes.

## Trajectory
### Turn 1
**Action:**
```
Open the fresh Persona Rehearsal bundle and select Starter in Character Library.
```
**Observation:**
```
The packaged UI offered Starter and Lean Athletic Woman. Starter was placed and reported one skin, one clip and 119 controls through MCP.
```

### Turn 2
**Action:**
```
python3 /tmp/persona-release-mb0VAM/live.py '/tmp/persona-release-mb0VAM/Persona Rehearsal.app/Contents/MacOS/ForeplaySandbox' 17785 prepare
```
**Observation:**
```
Cold Lean Athletic Woman placement timed out on the prior build. Sampling the editor showed RGBA texture conversion in the main-thread GLB load, with 4K albedo and normal maps.
```

### Turn 3
**Action:**
```
Edit PersonaSandbox loading, local MCP prepare/place, native wizard panel, and macOS studio launch.
```
**Observation:**
```
GLB preparation has a bounded background decode. MCP waits for a ready model before requesting scene insertion. Studio now has a dedicated preference identity and a visual local wizard.
```

### Turn 4
**Action:**
```
CARGO_TARGET_DIR=/tmp/persona-provider-http.RclWYk/target cargo test --offline -j 2 --manifest-path /tmp/persona-release-mb0VAM/document-check/Cargo.toml --test character_document
```
**Observation:**
```
Four tests passed against the exact CharacterDocument source and workspace tests, including revision-preserving history copy and relocation.
```

### Turn 5
**Action:**
```
CARGO_TARGET_DIR=/tmp/persona-provider-http.RclWYk/target cargo run --offline -q --manifest-path /tmp/persona-release-mb0VAM/document-check/Cargo.toml -- /tmp/persona-release-mb0VAM/history '/Users/xmacbookm5/Projects/persona/Persona-Native-Starter/MHR Full Body Starter - Studio Shorts.glb'
```
**Observation:**
```
Real relocated starter revisions 1 and 2 kept blink values 0.25 and 0.75 and identical source digest. Publishing revision 3 at the original location left the exported history unchanged.
```

### Turn 6
**Action:**
```
Compile the exact persona_wizard.rs module with rustc --edition=2024 --crate-type lib --emit=metadata using the cloned workspace egui and super-persona artifacts.
```
**Observation:**
```
Type check passed for the native wizard module. This gate does not exercise a GUI session.
```

### Turn 7
**Action:**
```
python3 -B scripts/verify-persona-preview.py '/tmp/persona-release-mb0VAM/Packaging Check.app'
```
**Observation:**
```
Passed clean-copy signing, distinct Studio preference identity, embedded licensed MHR starter, bundled Polymour CLI and six MCP schemas. This static package check used the prior executable.
```

### Turn 8
**Action:**
```
python3 -B -m unittest -v scripts.test_persona_houdini_live
```
**Observation:**
```
Three tests passed, including real OSC datagrams with mocked HOM callbacks.
```

## Verifier Notes
Portable history command passed after the final character-document edit. The new complete native cold-load and GUI interaction acceptance awaits the current Foreplay editor link.
