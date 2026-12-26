# Gap Ledger — `eris-living-world` (Fresh Wave 2 `GAP_AUDITOR`)

- **Verdict:** `PASS_WITH_NOTES` (**0 P0, 0 P1, 6 P2**)
- **Date:** 2026-12-26 · Branch `gemini/eris-living-world` @ `d07c00c9` (synced with `origin/master` `a54b2036`)
- **Verified (`--release`, `-j 2`, sequential):** `talk_audit` PASS (`1.49 s`, `695 B/person`, `0.00%` repeat, `100.0%` traced, `money_delta=0`) · `foreplay-eris` 18/18 (`bad_hour_memory`, `media_economy`, `talk_system`, `ursula_wire`, `world_bus`) · `foreplay-motion` 4/4 (`eris_link`).
- **Cross-Repo Contract Parity:** `15/15` `npc_markup.rs` tags · `22/22` `VOICE_ANCHORS_22` · `29/29` `SINGERS` · `13/13` `SpeechProsodyConfig` · `12/12` `NpcTelemetry` · `15/15` `VisemeId` · `acoustic_raytrace.rs` `18_000/600 Hz` · `feeling.rs` `9/9` `PAIN_CHANNELS`.
- **Safety & Hygiene:** `0` `unsafe`, `0` prod `unwrap()`/`expect()`/`todo!`/`dbg!`, `0` new deps, `CLEANUP_OK=true`.

| ID | Sev | Location | Finding | Status |
| --- | --- | --- | --- | --- |
| G1 | P2 | `world_bus.rs:780-850, 1220-1240` | `state_checksum` hashes `events.len()` + last event only (omits earlier events, `street.bad`, `strain`, `drunk`, `heart`, `on`) & skips synthetic roads not in `land.roads`/`world.streets`. | Deferred to Wave 3 |
| G2 | P2 | `ursula_wire.rs:349-424` | `to_npc_markup` appends `line.text` verbatim without escaping `[...]`/`♪`/`<sing>` (safe for Eris templates; harden for untrusted player/LLM text). | Deferred to Wave 3 |
| G3 | P2 | `world_bus.rs:1248` | `let _ = media.ingest_world_events(world, 16);` drops ingested count (benign). | Deferred to Wave 3 |
| G4 | P2 | `ursula_wire.rs:7`, `world_bus.rs:8,1467` | Header wording "zero external dependencies" means zero *new* deps; `world.beings[pid]` assumes `world.people` in bounds. | Deferred to Wave 3 |
| G5 | P2 | `talk_audit` sample prose | Consecutive per-pair repeat is `0.00%`, yet cross-pair street samples share similar framing (`"Pardon me"` ×2, `"lent ... $80"` ×3). | Flavor polish |
| G6 | P2 | Wave 2 wiring | `ursula_wire`, `world_bus`, `eris_link` are verified standalone modules ready to be wired into live `fernbank_island` / player runtime callers in Wave 3. | Next wave |
